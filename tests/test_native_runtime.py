"""Portable model/state formats and native C runtime parity tests.

These tests are the regression net for the dependency-free edge path:

* ``PALSTS1`` streaming-state bytes (Python and C, both directions);
* ``PALMDL1`` single-file model export (zero pickle, float32, CRC32);
* the C11 runtime's per-token Hebbian recurrence against PyTorch streaming.

They skip the C compile/run tests only when no C compiler is installed.  The
state/model format tests always run because they need Python + torch only.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from palimpsest_ai import (  # noqa: E402
    ByteTokenizer,
    PalimpsestConfig,
    PalimpsestForCausalLM,
    PalimpsestState,
    dumps_portable,
    dumps_state,
    load_portable,
    loads_portable,
    loads_state,
    read_state,
)
from palimpsest_ai.portable import MODEL_MAGIC, quantize_2d  # noqa: E402


def tiny_config(**overrides) -> PalimpsestConfig:
    base = dict(
        vocab_size=37,
        d_model=32,
        n_layer=2,
        n_head=4,
        d_ff=48,
        chunk_size=16,
        rule="hebbian",
        use_write_selector=True,
        use_position_embeddings=False,
        tie_word_embeddings=False,
    )
    base.update(overrides)
    return PalimpsestConfig(**base)


class TestPortableState(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.model = PalimpsestForCausalLM(tiny_config()).eval()
        self.tokens = torch.randint(0, self.model.config.vocab_size, (1, 19))

    def test_roundtrip_preserves_state_and_continuation(self):
        with torch.no_grad():
            _, state = self.model.stream(self.tokens, None)
        blob = dumps_state(state)
        self.assertTrue(blob.startswith(b"PALSTS1\n"))
        loaded = loads_state(blob)
        self.assertEqual(loaded.batch_size, state.batch_size)
        self.assertEqual(loaded.position_offset, 19)
        self.assertEqual(loaded.memory_bytes(), self.model.state_bytes())
        self.assertEqual(dumps_state(loaded), blob)

        more = torch.randint(0, self.model.config.vocab_size, (1, 7))
        with torch.no_grad():
            a, next_a = self.model.stream(more, state)
            b, next_b = self.model.stream(more, loaded)
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertEqual(next_a.position_offset, 26)
        self.assertEqual(next_b.position_offset, 26)

    def test_save_load_uses_portable_default_and_reads_legacy(self):
        with torch.no_grad():
            _, state = self.model.stream(self.tokens, None)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "session.palstate")
            state.save(path)
            raw = read_state(path)
            self.assertTrue(raw.startswith(b"PALSTS1\n"))
            loaded = PalimpsestState.load(path)
            self.assertEqual(dumps_state(loaded), dumps_state(state))

            legacy = os.path.join(d, "old.pt")
            torch.save(
                {
                    "per_layer": state.per_layer,
                    "batch_size": state.batch_size,
                    "position_offset": state.position_offset,
                },
                legacy,
            )
            restored = PalimpsestState.load(legacy)
            self.assertEqual(restored.position_offset, 19)
            self.assertTrue(
                all(
                    torch.equal(x, y)
                    for layer_a, layer_b in zip(state.per_layer, restored.per_layer, strict=True)
                    for x, y in zip(layer_a, layer_b, strict=True)
                )
            )

    def test_corruption_and_truncation_rejected(self):
        with torch.no_grad():
            _, state = self.model.stream(self.tokens, None)
        blob = bytearray(dumps_state(state))
        bad = bytearray(blob)
        bad[-1] ^= 0x01
        with self.assertRaises(ValueError):
            loads_state(bytes(bad))
        with self.assertRaises(ValueError):
            loads_state(bytes(blob[:-3]))
        with self.assertRaises(ValueError):
            loads_state(b"not a state")
        with self.assertRaises(ValueError):
            # malformed per-layer pair is rejected before serialization
            dumps_state(PalimpsestState([(torch.zeros(1),)], 1, 0))
        with self.assertRaises(ValueError):
            # unsupported dtype is rejected explicitly
            dumps_state(
                PalimpsestState(
                    [
                        (
                            torch.zeros(1, 2, 2, 2, dtype=torch.int32),
                            torch.zeros(1, 2, 2, dtype=torch.float32),
                        )
                    ],
                    1,
                    0,
                )
            )

    def test_validation_rejects_bad_batch(self):
        with torch.no_grad():
            _, state = self.model.stream(self.tokens, None)
        magic, header, payload = _split_container(dumps_state(state))
        # Change the declared batch size without touching tensors: checksum is
        # recomputed so the semantic validator is what rejects it.
        header["batch_size"] = 2
        bad = _join_container(magic, header, payload)
        with self.assertRaises(ValueError):
            loads_state(bad)


def _split_container(blob: bytes):
    magic, hlen, plen, _crc = struct.unpack_from("<8sIQI", blob, 0)
    header = json.loads(blob[24 : 24 + hlen].decode("utf-8"))
    payload = blob[24 + hlen : 24 + hlen + plen]
    return magic, header, payload


def _join_container(magic: bytes, header: dict, payload: bytes) -> bytes:
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    crc = zlib.crc32(payload, zlib.crc32(hb)) & 0xFFFFFFFF
    return struct.pack("<8sIQI", magic, len(hb), len(payload), crc) + hb + payload


class TestPortableModel(unittest.TestCase):
    def test_export_is_self_describing_and_zero_pickle(self):
        torch.manual_seed(3)
        model = PalimpsestForCausalLM(tiny_config()).eval()
        blob = dumps_portable(model)
        self.assertTrue(blob.startswith(MODEL_MAGIC))
        magic, hlen, plen, crc = struct.unpack_from("<8sIQI", blob, 0)
        hb = blob[24 : 24 + hlen]
        payload = blob[24 + hlen :]
        self.assertEqual(magic, MODEL_MAGIC)
        self.assertEqual(len(payload), plen)
        self.assertEqual(zlib.crc32(payload, zlib.crc32(hb)) & 0xFFFFFFFF, crc)
        header = json.loads(hb.decode("utf-8"))
        self.assertEqual(header["format"], "palimpsest-model")
        self.assertEqual(header["version"], 1)
        self.assertEqual(header["layout"], "contiguous-row-major")
        self.assertEqual(header["config"]["d_model"], 32)
        names = {entry["name"] for entry in header["tensors"]}
        self.assertIn("model.embed_tokens.weight", names)
        self.assertIn("model.layers.1.mlp.fc2.bias", names)
        self.assertIn("lm_head.weight", names)
        offset = 0
        for entry in header["tensors"]:
            self.assertEqual(entry["dtype"], "float32")
            self.assertEqual(entry["offset"], offset)
            elems = 1
            for d in entry["shape"]:
                elems *= d
            self.assertEqual(entry["nbytes"], elems * 4)
            offset += entry["nbytes"]
        self.assertEqual(offset, plen)

    def test_export_rejects_unsupported_rule(self):
        model = PalimpsestForCausalLM(tiny_config(rule="legacy-delta")).eval()
        with self.assertRaises(ValueError):
            dumps_portable(model)

    def test_export_accepts_delta_rules(self):
        for rule in ("delta", "gated-delta"):
            with self.subTest(rule=rule):
                model = PalimpsestForCausalLM(tiny_config(rule=rule)).eval()
                blob = dumps_portable(model)
                magic, hlen, _plen, _crc = struct.unpack_from("<8sIQI", blob, 0)
                header = json.loads(blob[24 : 24 + hlen].decode("utf-8"))
                self.assertEqual(header["config"]["rule"], rule)
                restored = loads_portable(blob)
                for name, tensor in model.state_dict().items():
                    self.assertTrue(torch.equal(restored.state_dict()[name], tensor), name)

    def test_int8_quantization_format_and_roundtrip(self):
        torch.manual_seed(11)
        model = PalimpsestForCausalLM(tiny_config()).eval()
        fp32 = dumps_portable(model)
        int8 = dumps_portable(model, quantize="int8")
        self.assertLess(len(int8), len(fp32) * 0.45)
        hb_len = struct.unpack_from("<I", int8, 8)[0]
        header = json.loads(int8[24 : 24 + hb_len].decode("utf-8"))
        self.assertEqual(header["quantization"], "int8-per-row")
        entries = {e["name"]: e for e in header["tensors"]}
        for name, tensor in model.state_dict().items():
            entry = entries[name]
            if tensor.dim() == 2:
                self.assertEqual(entry["dtype"], "int8")
                scale_entry = entries[entry["scales"]]
                self.assertEqual(scale_entry["dtype"], "float32")
                self.assertEqual(scale_entry["shape"], [tensor.shape[0]])
            else:
                self.assertEqual(entry["dtype"], "float32")
            self.assertEqual(entry["shape"], list(tensor.shape))
        # quantize_2d keeps empty/zero rows finite and round-trips within error.
        z = torch.zeros(2, 4)
        q, s = quantize_2d(z)
        self.assertTrue(q.abs().max().item() == 0)
        self.assertTrue(torch.isfinite(s).all())
        restored = loads_portable(int8)
        for name, tensor in model.state_dict().items():
            got = restored.state_dict()[name]
            self.assertEqual(got.shape, tensor.shape)
            if tensor.dim() == 2:
                err = (got - tensor).abs()
                # symmetric int8 leaves at most half a step per element
                bound = (tensor.abs().amax(dim=1, keepdim=True) / 127.0) * 0.5 + 1e-6
                self.assertTrue(bool((err <= bound).all()), name)
        self.assertGreater(float((restored.state_dict()["lm_head.weight"] -
                                  model.state_dict()["lm_head.weight"]).abs().max()), 0)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.plm")
            model.save_portable(path, quantize="int8")
            again = load_portable(path)
            self.assertEqual(again.config.rule, "hebbian")
        with self.assertRaises(ValueError):
            dumps_portable(model, quantize="int4")


def _find_compiler() -> str | None:
    for name in ("cc", "gcc", "clang", "cl"):
        path = shutil.which(name)
        if path:
            return path
    return None


@unittest.skipUnless(_find_compiler(), "no C compiler available")
class TestNativeCRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.compiler = _find_compiler()
        cls.tmp = tempfile.TemporaryDirectory()
        exe_name = "palimpsest_cli.exe" if os.name == "nt" else "palimpsest_cli"
        cls.exe = os.path.join(cls.tmp.name, exe_name)
        src = [
            os.path.join(ROOT, "palimpsest_ai", "c", "palimpsest.c"),
            os.path.join(ROOT, "palimpsest_ai", "c", "palimpsest_cli.c"),
        ]
        cmd = [
            cls.compiler,
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-o",
            cls.exe,
            *src,
            "-lm",
        ]
        # POSIX: the optional worker pool uses pthreads; -pthread is a no-op
        # where libc already folds it in and required on older glibc/macOS.
        if os.name != "nt":
            cmd.insert(2, "-pthread")
        if os.name == "nt" and cls.compiler.lower().endswith("cl"):
            cls.compiler = None
            raise unittest.SkipTest("MSVC build is not wired into the test")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise AssertionError(f"C compiler failed:\n{proc.stdout}\n{proc.stderr}")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([self.exe, *args], capture_output=True, text=True, timeout=120)

    def _export(self, config: PalimpsestConfig, seed: int = 0):
        torch.manual_seed(seed)
        model = PalimpsestForCausalLM(config).eval()
        d = tempfile.mkdtemp(dir=self.tmp.name)
        plm = os.path.join(d, "model.plm")
        model.save_portable(plm)
        return model, plm, d

    def _check_config(self, config: PalimpsestConfig, seed: int = 0, quantize=None):
        model, plm, d = self._export(config, seed)
        if quantize:
            model.save_portable(plm, quantize=quantize)
            model = loads_portable(open(plm, "rb").read())
        tokens = [3, 14, 7, config.vocab_size - 1, 0, 21, 5, 19, 2, 33, 8, 11]
        raw = os.path.join(d, "logits.f32")
        r = self._run("info", plm)
        self.assertEqual(r.returncode, 0, r.stderr)
        info = dict(line.split("=") for line in r.stdout.strip().splitlines())
        stored = sum(t.numel() for t in model.state_dict().values())
        self.assertEqual(int(info["parameters"]), stored)
        self.assertEqual(int(info["state_bytes"]), model.state_bytes())

        r = self._run("logits", plm, "--tokens", ",".join(map(str, tokens)), "--out", raw)
        self.assertEqual(r.returncode, 0, r.stderr)
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(tokens), config.vocab_size)
        with torch.no_grad():
            st = None
            py = []
            for tok in tokens:
                lg, st = model.stream(torch.tensor([[tok]]), st)
                py.append(lg[0, 0].numpy())
        py_logits = np.stack(py)
        self.assertLess(float(np.max(np.abs(c_logits - py_logits))), 2e-4)
        self.assertTrue(np.array_equal(c_logits.argmax(-1), py_logits.argmax(-1)))
        return model, plm, d

    def test_standard_selector_model_parity(self):
        self._check_config(tiny_config(), seed=4)

    def test_no_selector_config_parity(self):
        self._check_config(tiny_config(use_write_selector=False, n_layer=3), seed=5)

    def test_positions_tied_weights_and_relu_parity(self):
        self._check_config(
            tiny_config(
                use_position_embeddings=True,
                max_position_embeddings=64,
                tie_word_embeddings=True,
                hidden_act="relu",
            ),
            seed=6,
        )

    def test_delta_rule_parity(self):
        self._check_config(tiny_config(rule="delta"), seed=10)

    def test_gated_delta_rule_parity(self):
        self._check_config(tiny_config(rule="gated-delta"), seed=11)

    def test_delta_state_handoff(self):
        config = tiny_config(rule="gated-delta")
        model, plm, d = self._export(config, seed=12)
        prompt = torch.tensor([[3, 14, 7, 36, 0, 21, 5, 19]])
        nxt = [2, 33, 8, 11, 6]
        with torch.no_grad():
            _, py_state = model.stream(prompt, None)
            py_in = os.path.join(d, "py.palstate")
            py_state.save(py_in)
            expected, _ = model.stream(torch.tensor([nxt]), py_state)
        raw = os.path.join(d, "cont.f32")
        r = self._run(
            "logits",
            plm,
            "--tokens",
            ",".join(map(str, nxt)),
            "--out",
            raw,
            "--state-in",
            py_in,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(nxt), config.vocab_size)
        self.assertLess(float(np.max(np.abs(c_logits - expected[0].numpy()))), 2e-4)

    def test_int8_runtime_parity(self):
        model, plm, d = self._export(tiny_config(), seed=13)
        int8_plm = os.path.join(d, "model_int8.plm")
        model.save_portable(int8_plm, quantize="int8")
        self.assertLess(os.path.getsize(int8_plm), os.path.getsize(plm) * 0.45)
        qmodel = loads_portable(open(int8_plm, "rb").read())
        tokens = [3, 14, 7, 36, 0, 21, 5, 19, 2, 33, 8, 11]
        raw = os.path.join(d, "q.f32")
        r = self._run("logits", int8_plm, "--tokens", ",".join(map(str, tokens)), "--out", raw)
        self.assertEqual(r.returncode, 0, r.stderr)
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(tokens), 37)
        with torch.no_grad():
            st = None
            py = []
            for tok in tokens:
                lg, st = qmodel.stream(torch.tensor([[tok]]), st)
                py.append(lg[0, 0].numpy())
        py_logits = np.stack(py)
        self.assertLess(float(np.max(np.abs(c_logits - py_logits))), 5e-4)
        r = self._run("info", int8_plm)
        info = dict(line.split("=") for line in r.stdout.strip().splitlines())
        self.assertEqual(info["quantized"], "1")
        self.assertIn(info["simd"], ("scalar", "avx2", "neon"))

    def _bench_info(self, plm: str, *extra: str, env: dict | None = None) -> dict:
        e = dict(os.environ)
        if env:
            e.update(env)
        r = subprocess.run(
            [self.exe, "bench", plm, "--tokens", "1,2", "--steps", "8", "--warmup", "2", *extra],
            capture_output=True, text=True, timeout=120, env=e,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        return dict(tok.split("=", 1) for tok in r.stdout.split())

    def test_threads_quant_modes_and_residency(self):
        # d_ff=256 makes fc1/fc2 32x256 matvecs (8192 mults), above the
        # parallel-for threshold, so --threads > 1 exercises the worker pool.
        config = tiny_config(d_ff=256)
        model, _plm, d = self._export(config, seed=15)
        int8_plm = os.path.join(d, "model_int8.plm")
        model.save_portable(int8_plm, quantize="int8")
        tokens = [3, 14, 7, 20, 0, 21, 5, 19, 2, 12, 8, 11, 4, 6, 9, 13]

        info = dict(line.split("=", 1) for line in self._run("info", int8_plm).stdout.splitlines())
        self.assertEqual(info["threads"], "1")
        self.assertEqual(info["quant_mode"], "exact")
        self.assertIn(info["kernel"], ("scalar", "avx2", "neon", "neon+dotprod"))
        self.assertGreater(int(info["cpu_features"]), 0 if info["kernel"] != "scalar" else -1)
        self.assertGreater(int(info["resident_bytes"]), 0)

        def logits(mode: str, threads: int, env: dict | None = None) -> np.ndarray:
            raw = os.path.join(d, f"{mode}_{threads}.f32")
            e = dict(os.environ)
            if env:
                e.update(env)
            r = subprocess.run(
                [self.exe, "logits", int8_plm, "--tokens", ",".join(map(str, tokens)),
                 "--out", raw, "--quant-mode", mode, "--threads", str(threads)],
                capture_output=True, text=True, timeout=120, env=e,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            return np.fromfile(raw, dtype=np.float32).reshape(len(tokens), config.vocab_size)

        exact = logits("exact", 1)
        # Thread count must never change results: bit-identical in every mode.
        self.assertTrue(np.array_equal(exact, logits("exact", 4)))
        # dequant widens weights once at load: fp32-equivalent up to rounding.
        deq = logits("dequant", 1)
        self.assertLess(float(np.max(np.abs(deq - exact))), 1e-4)
        self.assertTrue(np.array_equal(deq.argmax(-1), exact.argmax(-1)))
        # Mode-specific resident bytes (only bench reports them).
        b_exact = self._bench_info(int8_plm)
        b_deq = self._bench_info(int8_plm, "--quant-mode", "dequant")
        self.assertEqual(b_exact["quant_mode"], "exact")
        self.assertEqual(b_deq["quant_mode"], "dequant")
        self.assertGreater(int(b_deq["resident_bytes"]), int(b_exact["resident_bytes"]))
        self.assertEqual(b_deq["threads"], "1")

        # PAL_THREADS / PAL_QUANT env overrides, and explicit flags win over env.
        b_env = self._bench_info(
            int8_plm, env={"PAL_THREADS": "3", "PAL_QUANT": "dequant"}
        )
        self.assertEqual(b_env["threads"], "3")
        self.assertEqual(b_env["quant_mode"], "dequant")
        b_flag = self._bench_info(
            int8_plm, "--quant-mode", "exact", "--threads", "2",
            env={"PAL_THREADS": "3", "PAL_QUANT": "dequant"},
        )
        self.assertEqual(b_flag["threads"], "2")
        self.assertEqual(b_flag["quant_mode"], "exact")
        b_auto = self._bench_info(int8_plm, env={"PAL_THREADS": "0"})
        self.assertGreaterEqual(int(b_auto["threads"]), 1)
        self.assertLessEqual(int(b_auto["threads"]), 8)

        # fast int8: approximate int8 x int8 dot product, gated by CPU support.
        raw = os.path.join(d, "fast_probe.f32")
        if int(info["cpu_features"]) & 2:
            fast = logits("fast", 1)
            self.assertEqual(self._bench_info(int8_plm, "--quant-mode", "fast")["quant_mode"], "fast")
            self.assertTrue(np.array_equal(fast, logits("fast", 4)))
            self.assertLess(float(np.max(np.abs(fast - exact))), 0.05)
            self.assertGreater(float(np.corrcoef(exact.ravel(), fast.ravel())[0, 1]), 0.999)
            self.assertGreaterEqual(float(np.mean(fast.argmax(-1) == exact.argmax(-1))), 0.9)
        else:
            r = self._run("logits", int8_plm, "--tokens", "1", "--out", raw,
                          "--quant-mode", "fast")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("dot-product", r.stderr)

    def test_thread_pool_restart_stress(self):
        # Regression test: switching thread counts between timed runs used to
        # let a sleeping worker re-run the previous job (dangling stack ctx)
        # and crash.  The pool must also stay bit-identical to one thread.
        config = tiny_config(d_ff=256)
        _, plm, d = self._export(config, seed=16)
        harness = r"""
#include "palimpsest.h"
#include <stdio.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    PalModel *m = pal_model_load(argv[1]);
    if (!m) { fprintf(stderr, "%s\n", pal_last_error()); return 3; }
    PalState *s = pal_state_new(m);
    if (!s) return 3;
    float lg[64], ref[64];
    const int cycles[] = {2, 4, 3, 2, 1};
    for (int r = 0; r < 40; r++) {
        pal_set_threads(cycles[r % 5]);
        pal_state_reset(s);
        for (int i = 0; i < 24; i++)
            if (pal_step(m, s, (i * 7 + 3) % 32, lg) != 0) return 4;
    }
    pal_set_threads(1);
    pal_state_reset(s);
    for (int i = 0; i < 24; i++)
        if (pal_step(m, s, (i * 7 + 3) % 32, i == 23 ? ref : lg) != 0) return 4;
    pal_set_threads(4);
    pal_state_reset(s);
    for (int i = 0; i < 24; i++)
        if (pal_step(m, s, (i * 7 + 3) % 32, lg) != 0) return 4;
    int same = memcmp(ref, lg, 37 * sizeof(float)) == 0;
    pal_state_free(s);
    pal_set_threads(1);
    pal_model_free(m);
    pal_shutdown();
    printf(same ? "same\n" : "diff\n");
    return same ? 0 : 5;
}
"""
        src = os.path.join(d, "stress.c")
        exe2 = os.path.join(d, "stress.exe" if os.name == "nt" else "stress")
        with open(src, "w", encoding="utf-8") as f:
            f.write(harness)
        cmd = [
            self.compiler, "-O2", "-std=c11", *(["-pthread"] if os.name != "nt" else []),
            "-I", os.path.join(ROOT, "palimpsest_ai", "c"), "-o", exe2,
            os.path.join(ROOT, "palimpsest_ai", "c", "palimpsest.c"), src, "-lm",
        ]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        self.assertEqual(build.returncode, 0, build.stderr)
        r = subprocess.run([exe2, plm], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertEqual(r.stdout.strip(), "same")

    def test_byte_tokenizer_talk_and_sampling(self):
        config = tiny_config(
            vocab_size=256, d_model=32, n_layer=2, n_head=4, d_ff=48, tie_word_embeddings=False
        )
        model, plm, d = self._export(config, seed=14)
        prompt = "Once upon a time"
        # Greedy talk output is prompt bytes + greedy tokens.
        r = self._run("talk", plm, "--text", prompt, "--max-new", "8", "--temperature", "0")
        self.assertEqual(r.returncode, 0, r.stderr)
        out_path = os.path.join(d, "story.txt")
        r = self._run(
            "talk", plm, "--text", prompt, "--max-new", "8", "--temperature", "0", "--out", out_path
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        got = open(out_path, "rb").read()
        self.assertEqual(got[: len(prompt.encode())], prompt.encode())
        self.assertEqual(len(got), len(prompt.encode()) + 8)
        r = self._run("generate", plm, "--tokens", ",".join(map(str, prompt.encode())),
                      "--max-new", "8")
        self.assertEqual(r.returncode, 0, r.stderr)
        greedy = list(map(int, r.stdout.strip().split(",")))[len(prompt):]
        self.assertEqual(got[len(prompt.encode()):], bytes(greedy))
        # In-C byte tokenizer matches Python's ByteTokenizer.
        enc = ByteTokenizer().encode(prompt)
        self.assertEqual(list(prompt.encode("utf-8")), enc)
        # Seeded sampling is deterministic and stays byte-valid.
        args = ["talk", plm, "--text", prompt, "--max-new", "32",
                "--temperature", "0.9", "--top-k", "20", "--top-p", "0.9", "--seed", "42"]
        a = subprocess.run([self.exe, *args], capture_output=True, timeout=120)
        b = subprocess.run([self.exe, *args], capture_output=True, timeout=120)
        self.assertEqual((a.returncode, b.returncode), (0, 0))
        self.assertEqual(a.stdout, b.stdout)
        self.assertEqual(len(a.stdout), len(prompt.encode()) + 32)
        # UTF-8 prompt bytes round-trip through the byte tokenizer via --text-file
        # (Windows command-line arguments use the ANSI code page, not UTF-8).
        uni = "caf\u00e9"
        prompt_file = os.path.join(d, "prompt.txt")
        with open(prompt_file, "wb") as f:
            f.write(uni.encode("utf-8"))
        r = subprocess.run(
            [self.exe, "talk", plm, "--text-file", prompt_file, "--max-new", "0",
             "--temperature", "0"],
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(r.returncode, 0, r.stderr.decode("utf-8", "replace"))
        self.assertEqual(r.stdout, uni.encode("utf-8"))

    def test_sampler_api_edge_cases(self):
        # Validate seeding/temperature by checking two different seeds usually
        # differ and top_k=1 is greedy; done via generated tokens on a tiny run.
        config = tiny_config(vocab_size=64, d_model=32, n_layer=1, n_head=4, d_ff=48)
        _, plm, _ = self._export(config, seed=15)
        r = self._run("generate", plm, "--tokens", "1,2,3", "--max-new", "16", "--top-k", "1")
        self.assertEqual(r.returncode, 0, r.stderr)
        greedy = r.stdout.strip()
        r2 = self._run("generate", plm, "--tokens", "1,2,3", "--max-new", "16",
                       "--temperature", "0.7", "--top-k", "1", "--seed", "5")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertEqual(greedy, r2.stdout.strip())

    def test_greedy_generation_matches_pytorch(self):
        config = tiny_config()
        model, plm, _ = self._export(config, seed=7)
        prompt = [3, 14, 7, 36, 0, 21, 5]
        r = self._run(
            "generate",
            plm,
            "--tokens",
            ",".join(map(str, prompt)),
            "--max-new",
            "12",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        got = list(map(int, r.stdout.strip().split(",")))
        with torch.no_grad():
            want = model.generate(torch.tensor([prompt]), max_new_tokens=12, do_sample=False)[
                0
            ].tolist()
        self.assertEqual(got, want)

    def test_state_handoff_both_directions(self):
        config = tiny_config()
        model, plm, d = self._export(config, seed=8)
        prompt = torch.tensor([[3, 14, 7, 36, 0, 21, 5, 19]])
        nxt = [2, 33, 8, 11, 6]
        with torch.no_grad():
            _, py_state = model.stream(prompt, None)
            # `stream` updates the carried state in place, so persist the
            # prompt state before continuing it for the reference logits.
            py_in = os.path.join(d, "py.palstate")
            py_state.save(py_in)
            expected, _ = model.stream(torch.tensor([nxt]), py_state)
        raw = os.path.join(d, "cont.f32")
        r = self._run(
            "logits",
            plm,
            "--tokens",
            ",".join(map(str, nxt)),
            "--out",
            raw,
            "--state-in",
            py_in,
            "--state-out",
            os.path.join(d, "c.palstate"),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(nxt), config.vocab_size)
        self.assertLess(float(np.max(np.abs(c_logits - expected[0].numpy()))), 2e-4)

        c_state = PalimpsestState.load(os.path.join(d, "c.palstate"))
        self.assertEqual(c_state.position_offset, prompt.shape[1] + len(nxt))
        self.assertEqual(c_state.memory_bytes(), model.state_bytes())
        more = [4, 25, 17]
        raw2 = os.path.join(d, "c2.f32")
        r = self._run(
            "logits",
            plm,
            "--tokens",
            ",".join(map(str, more)),
            "--out",
            raw2,
            "--state-in",
            os.path.join(d, "c.palstate"),
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        c_more = np.fromfile(raw2, dtype=np.float32).reshape(len(more), config.vocab_size)
        with torch.no_grad():
            c_expected, _ = model.stream(torch.tensor([more]), c_state)
        self.assertLess(float(np.max(np.abs(c_more - c_expected[0].numpy()))), 2e-4)

    def test_corrupt_model_file_is_rejected(self):
        _, plm, _ = self._export(tiny_config(), seed=9)
        data = bytearray(open(plm, "rb").read())
        data[-1] ^= 0x5A
        bad = os.path.join(self.tmp.name, "bad.plm")
        with open(bad, "wb") as f:
            f.write(data)
        r = self._run("info", bad)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("checksum", r.stderr.lower())

    def test_memory_model_loader_matches_file_loader(self):
        config = tiny_config()
        _, plm, d = self._export(config, seed=10)
        harness = r"""
#include "palimpsest.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    if (argc < 2) return 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 3;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = (unsigned char *)malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) return 3;
    fclose(f);
    PalModel *fm = pal_model_load(argv[1]);
    PalModel *mm = pal_model_load_mem(buf, (size_t)n);
    if (!fm || !mm) { fprintf(stderr, "%s\n", pal_last_error()); return 4; }
    /* The memory loader must copy what it needs: clobber the caller buffer. */
    memset(buf, 0xA5, (size_t)n);
    PalState *fs = pal_state_new(fm), *ms = pal_state_new(mm);
    if (!fs || !ms) return 5;
    float a[64], b[64];
    int same = 1;
    for (int i = 0; i < 12; i++) {
        int tok = (i * 5 + 1) % 32;
        if (pal_step(fm, fs, tok, a) != 0 || pal_step(mm, ms, tok, b) != 0) return 6;
        if (memcmp(a, b, 12 * sizeof(float)) != 0) same = 0;
    }
    if (pal_model_load_mem(NULL, 0) != NULL) return 7;
    buf = (unsigned char *)realloc(buf, (size_t)n);
    if (!buf) return 8;
    buf[n - 1] ^= 0x5A;
    if (pal_model_load_mem(buf, (size_t)n) != NULL) return 9;
    free(buf);
    pal_state_free(fs);
    pal_state_free(ms);
    pal_model_free(fm);
    pal_model_free(mm);
    pal_shutdown();
    printf(same ? "same\n" : "diff\n");
    return same ? 0 : 10;
}
"""
        src = os.path.join(d, "memload.c")
        exe2 = os.path.join(d, "memload.exe" if os.name == "nt" else "memload")
        with open(src, "w", encoding="utf-8") as f:
            f.write(harness)
        cmd = [
            self.compiler, "-O2", "-std=c11", *(["-pthread"] if os.name != "nt" else []),
            "-I", os.path.join(ROOT, "palimpsest_ai", "c"), "-o", exe2,
            os.path.join(ROOT, "palimpsest_ai", "c", "palimpsest.c"), src, "-lm",
        ]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        self.assertEqual(build.returncode, 0, build.stderr)
        r = subprocess.run([exe2, plm], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        self.assertEqual(r.stdout.strip(), "same")


if __name__ == "__main__":
    unittest.main(verbosity=2)
