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
    PalimpsestConfig,
    PalimpsestForCausalLM,
    PalimpsestState,
    dumps_state,
    loads_state,
    read_state,
)
from palimpsest_ai.portable import MODEL_MAGIC, dumps_portable  # noqa: E402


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
        model = PalimpsestForCausalLM(tiny_config(rule="delta")).eval()
        with self.assertRaises(ValueError):
            dumps_portable(model)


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

    def _check_config(self, config: PalimpsestConfig, seed: int = 0):
        model, plm, d = self._export(config, seed)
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
