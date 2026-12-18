"""Measure parity, state hand-off and decode speed of the native C runtime.

Builds ``palimpsest_ai/c`` with the system C compiler, exports models to
``PALMDL1``, and compares the native runtime against a PyTorch fp32 reference
on the same machine:

* per-token logits parity (C streaming vs. one-shot PyTorch forward, which is
  checked equal to token-by-token ``stream`` in the test suite);
* greedy generation token-by-token parity;
* ``PALSTS1`` state hand-off C -> Python and Python -> C;
* single-thread native decode throughput for 300 steps;
* on x86-64, scalar vs AVX2 builds of the same C source;
* float32 vs per-row int8 quantized weights (file size, logit error, speed);
* Hebbian, delta and gated-delta fast-weight rules;
* the bundled trained byte-level TinyStories demo model when present.

This is a desktop-CPU benchmark.  The default/tiny configs use random weights
so they measure kernel parity/speed only; the trained demo run is a tiny
464k-parameter byte model, not a frontier-quality result.  Pass ``--out FILE``
to write the JSON used in ``evidence/native_runtime_2026-12-15/results.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from palimpsest_ai import (  # noqa: E402
    ByteTokenizer,
    PalimpsestConfig,
    PalimpsestForCausalLM,
    PalimpsestState,
    loads_portable,
)


def find_compiler() -> str:
    for name in ("cc", "gcc", "clang"):
        path = shutil.which(name)
        if path:
            return path
    raise SystemExit("no C compiler found (need cc, gcc, or clang)")


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}")
    return proc


def compile_exe(compiler: str, out_dir: Path, tag: str, extra: list[str]) -> Path:
    exe = out_dir / (f"palimpsest_cli_{tag}.exe" if os.name == "nt" else f"palimpsest_cli_{tag}")
    run(
        [
            compiler,
            "-O3",
            "-std=c11",
            *(["-pthread"] if os.name != "nt" else []),
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-Werror",
            *extra,
            "-o",
            str(exe),
            str(ROOT / "palimpsest_ai" / "c" / "palimpsest.c"),
            str(ROOT / "palimpsest_ai" / "c" / "palimpsest_cli.c"),
            "-lm",
        ]
    )
    return exe


def parse_info(stdout: str) -> dict:
    info: dict[str, int | str] = {}
    for line in stdout.strip().splitlines():
        key, value = line.split("=", 1)
        try:
            info[key] = int(value)
        except ValueError:
            info[key] = value
    return info


def measure(
    exe: Path,
    name: str,
    cfg: PalimpsestConfig,
    prompt_bytes: str,
    steps: int,
    warmup: int,
    max_new: int,
    *,
    quantize: str | None = None,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    print(f"[{name}] building model and prompt", flush=True)
    model = PalimpsestForCausalLM(cfg).eval()
    tokens = [t for t in ByteTokenizer().encode(prompt_bytes) if t < cfg.vocab_size]
    tokens = tokens[:64]
    assert tokens
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        plm = td / "model.plm"
        model.save_portable(plm, quantize=quantize)
        reference_model = loads_portable(plm.read_bytes()) if quantize else model
        info = parse_info(run([str(exe), "info", str(plm)]).stdout)

        # 1) C streaming logits vs one-shot PyTorch reference.
        raw = td / "logits.f32"
        state_path = td / "after_prompt.palstate"
        run(
            [
                str(exe),
                "logits",
                str(plm),
                "--tokens",
                ",".join(map(str, tokens)),
                "--out",
                str(raw),
                "--state-out",
                str(state_path),
            ]
        )
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(tokens), cfg.vocab_size)
        with torch.no_grad():
            py_logits = reference_model(torch.tensor([tokens])).logits[0].numpy()
        max_diff = float(np.max(np.abs(c_logits - py_logits)))
        mean_diff = float(np.mean(np.abs(c_logits - py_logits)))
        argmax_agree = float(np.mean(c_logits.argmax(-1) == py_logits.argmax(-1)))
        extra: dict[str, float] = {}
        if quantize:
            with torch.no_grad():
                fp32_logits = model(torch.tensor([tokens])).logits[0].numpy()
            extra["quantization_vs_fp32_logits_max_abs_diff"] = float(
                np.max(np.abs(py_logits - fp32_logits))
            )
            extra["quantization_vs_fp32_argmax_agreement"] = float(
                np.mean(py_logits.argmax(-1) == fp32_logits.argmax(-1))
            )

        # 2) greedy generation parity (fresh state, same prompt).
        gen = run(
            [
                str(exe),
                "generate",
                str(plm),
                "--tokens",
                ",".join(map(str, tokens)),
                "--max-new",
                str(max_new),
            ]
        ).stdout.strip()
        c_gen = list(map(int, gen.split(",")))
        with torch.no_grad():
            py_gen = reference_model.generate(
                torch.tensor([tokens]), max_new_tokens=max_new, do_sample=False
            )[0].tolist()

        # 3) C state -> Python continuation logits.
        probe = [tokens[-1], tokens[0], tokens[len(tokens) // 2]]
        handoff = PalimpsestState.load(state_path)
        with torch.no_grad():
            py_cont, _ = reference_model.stream(torch.tensor([probe]), handoff)
        raw2 = td / "cont.f32"
        run(
            [
                str(exe),
                "logits",
                str(plm),
                "--tokens",
                ",".join(map(str, probe)),
                "--out",
                str(raw2),
                "--state-in",
                str(state_path),
            ]
        )
        c_cont = np.fromfile(raw2, dtype=np.float32).reshape(len(probe), cfg.vocab_size)
        c_to_py_diff = float(np.max(np.abs(c_cont - py_cont[0].numpy())))

        # 4) Python state -> C continuation logits.
        with torch.no_grad():
            _, py_state = reference_model.stream(torch.tensor([tokens]), None)
        py_state_path = td / "py.palstate"
        py_state.save(py_state_path)
        with torch.no_grad():
            py_expected, _ = reference_model.stream(torch.tensor([probe]), py_state)
        raw3 = td / "cont3.f32"
        run(
            [
                str(exe),
                "logits",
                str(plm),
                "--tokens",
                ",".join(map(str, probe)),
                "--out",
                str(raw3),
                "--state-in",
                str(py_state_path),
            ]
        )
        c_from_py = np.fromfile(raw3, dtype=np.float32).reshape(len(probe), cfg.vocab_size)
        py_to_c_diff = float(np.max(np.abs(c_from_py - py_expected[0].numpy())))

        # 5) native decode throughput (single process, single thread, logits included).
        print(f"[{name}] benchmark runs", flush=True)
        runs = []
        for _ in range(3):
            out = run(
                [
                    str(exe),
                    "bench",
                    str(plm),
                    "--tokens",
                    ",".join(map(str, tokens[:8])),
                    "--steps",
                    str(steps),
                    "--warmup",
                    str(warmup),
                ]
            ).stdout.strip()
            kv: dict[str, float | int] = {}
            for part in out.split():
                key, value = part.split("=", 1)
                kv[key] = float(value) if key in ("seconds", "tokens_per_second") else int(value)
            runs.append(kv)
        tps = sorted(r["tokens_per_second"] for r in runs)
        return {
            "name": name,
            "config": {
                key: getattr(cfg, key)
                for key in (
                    "vocab_size",
                    "d_model",
                    "n_layer",
                    "n_head",
                    "d_ff",
                    "chunk_size",
                    "rule",
                    "use_write_selector",
                    "use_position_embeddings",
                    "tie_word_embeddings",
                    "hidden_act",
                )
            },
            "params": model.num_parameters(),
            "state_bytes": model.state_bytes(),
            "info": info,
            "model_file_bytes": plm.stat().st_size,
            "prompt_tokens": len(tokens),
            "stream_logits_max_abs_diff": max_diff,
            "stream_logits_mean_abs_diff": mean_diff,
            "stream_logits_argmax_agreement": argmax_agree,
            **extra,
            "greedy_generation_identical": c_gen == py_gen,
            "greedy_generation_tokens": len(c_gen),
            "handoff_c_state_to_python_max_abs_diff": c_to_py_diff,
            "handoff_python_state_to_c_max_abs_diff": py_to_c_diff,
            "bench": {
                "steps": steps,
                "warmup": warmup,
                "runs": runs,
                "median_tokens_per_second": tps[1],
                "min_tokens_per_second": tps[0],
                "max_tokens_per_second": tps[2],
                "note": (
                    f"single-thread {info.get('simd', '?')} C on desktop CPU, "
                    f"{'int8' if quantize else 'fp32'} weights, logits included; "
                    "not a phone timing"
                ),
            },
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="write JSON results to this path")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=12)
    ap.add_argument("--no-avx2", action="store_true", help="skip the AVX2 build comparison")
    ap.add_argument("--no-trained", action="store_true", help="skip the bundled trained demo model")
    args = ap.parse_args()

    torch.set_num_threads(1)
    compiler = find_compiler()
    version = subprocess.run(
        [compiler, "--version"], capture_output=True, text=True
    ).stdout.splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="pal-native-bench-") as tmp:
        td = Path(tmp)
        scalar_exe = compile_exe(compiler, td, "scalar", [])
        simd_exes: list[tuple[str, Path]] = [("scalar", scalar_exe)]
        if not args.no_avx2:
            try:
                simd_exes.append(("avx2", compile_exe(compiler, td, "avx2", ["-mavx2"])))
                print("compiled native runtime with AVX2", flush=True)
            except RuntimeError as exc:
                print(f"AVX2 build skipped: {exc}", flush=True)
        print("compiled native runtime", flush=True)
        tiny = dict(
            vocab_size=256,
            d_model=128,
            n_layer=2,
            n_head=4,
            d_ff=512,
            chunk_size=64,
            rule="hebbian",
        )
        runs = []
        for tag, exe in simd_exes:
            runs.append(
                measure(
                    exe,
                    f"default_config_7.3M_hebbian_fp32_{tag}",
                    PalimpsestConfig(),
                    "The lamp was still on when she came home. She put the key on the table.",
                    args.steps,
                    args.warmup,
                    args.max_new,
                )
            )
            runs.append(
                measure(
                    exe,
                    f"default_config_7.3M_hebbian_int8_{tag}",
                    PalimpsestConfig(),
                    "The lamp was still on when she came home. She put the key on the table.",
                    args.steps,
                    args.warmup,
                    args.max_new,
                    quantize="int8",
                )
            )
            runs.append(
                measure(
                    exe,
                    f"tiny_demo_464k_hebbian_fp32_{tag}",
                    PalimpsestConfig(**tiny),
                    "The lamp was ",
                    args.steps,
                    args.warmup,
                    args.max_new,
                )
            )
            runs.append(
                measure(
                    exe,
                    f"tiny_demo_464k_hebbian_int8_{tag}",
                    PalimpsestConfig(**tiny),
                    "The lamp was ",
                    args.steps,
                    args.warmup,
                    args.max_new,
                    quantize="int8",
                )
            )
        for rule in ("delta", "gated-delta"):
            runs.append(
                measure(
                    scalar_exe,
                    f"tiny_demo_464k_{rule}_fp32_scalar",
                    PalimpsestConfig(**{**tiny, "rule": rule}),
                    "The lamp was ",
                    args.steps,
                    args.warmup,
                    args.max_new,
                )
            )
        if not args.no_trained:
            demo_dir = ROOT / "models" / "palimpsest-tiny-stories"
            if (demo_dir / "model.plm").exists():
                model = loads_portable((demo_dir / "model.plm").read_bytes()).eval()
                for tag, exe in simd_exes:
                    for quant, suffix in ((None, "fp32"), ("int8", "int8")):
                        name = f"trained_tinystories_demo_{suffix}_{tag}"
                        print(f"[{name}] using bundled trained weights", flush=True)
                        runs.append(
                            _measure_trained_demo(
                                exe, name, model, "Once upon a time", args.steps,
                                args.warmup, args.max_new, quant,
                            )
                        )

        results = {
            "measured_at": datetime.now(timezone.utc).isoformat(),
            "host_cpu": "13th Gen Intel(R) Core(TM) i7-13650HX (14 cores / 20 logical CPUs)",
            "host_platform": platform.platform(),
            "compiler": version,
            "compile_flags": "-O3 -std=c11 -Wall -Wextra -Wpedantic -Werror",
            "torch_version": torch.__version__,
            "torch_threads_for_python_reference": 1,
            "reference": "PyTorch fp32 one-shot forward (equal to token-by-token stream, see tests)",
            "note": (
                "All timings are desktop CPU, single-thread native C runtime. "
                "Random-weight configs measure kernel parity/speed only; the "
                "bundled trained 464k byte model is a tiny demo. No phone timing."
            ),
            "runs": runs,
        }
    text = json.dumps(results, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    for r in runs:
        print(
            f"{r['name']}: max|diff|={r['stream_logits_max_abs_diff']:.3g} "
            f"argmax={r['stream_logits_argmax_agreement']:.3f} "
            f"file={r['model_file_bytes']} "
            f"median_tps={r['bench']['median_tokens_per_second']:.1f}"
        )
    return 0


def _measure_trained_demo(
    exe: Path,
    name: str,
    model: PalimpsestForCausalLM,
    prompt_bytes: str,
    steps: int,
    warmup: int,
    max_new: int,
    quantize: str | None,
) -> dict:
    """Parity + decode timing for the bundled trained demo model."""
    cfg = model.config
    tokens = list(prompt_bytes.encode("utf-8"))[:64]
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        plm = td / "model.plm"
        model.save_portable(plm, quantize=quantize)
        reference_model = loads_portable(plm.read_bytes()) if quantize else model
        info = parse_info(run([str(exe), "info", str(plm)]).stdout)
        raw = td / "logits.f32"
        run([str(exe), "logits", str(plm), "--tokens",
             ",".join(map(str, tokens)), "--out", str(raw)])
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(tokens), cfg.vocab_size)
        with torch.no_grad():
            py_logits = reference_model(torch.tensor([tokens])).logits[0].numpy()
        max_diff = float(np.max(np.abs(c_logits - py_logits)))
        mean_diff = float(np.mean(np.abs(c_logits - py_logits)))
        argmax_agree = float(np.mean(c_logits.argmax(-1) == py_logits.argmax(-1)))
        gen = run(
            [
                str(exe),
                "generate",
                str(plm),
                "--tokens",
                ",".join(map(str, tokens)),
                "--max-new",
                str(max_new),
            ]
        ).stdout.strip()
        c_gen = list(map(int, gen.split(",")))
        with torch.no_grad():
            py_gen = reference_model.generate(
                torch.tensor([tokens]), max_new_tokens=max_new, do_sample=False
            )[0].tolist()
        extra: dict[str, float] = {}
        if quantize:
            with torch.no_grad():
                fp32_logits = model(torch.tensor([tokens])).logits[0].numpy()
            extra["quantization_vs_fp32_logits_max_abs_diff"] = float(
                np.max(np.abs(py_logits - fp32_logits))
            )
            extra["quantization_vs_fp32_argmax_agreement"] = float(
                np.mean(py_logits.argmax(-1) == fp32_logits.argmax(-1))
            )
        runs = []
        for _ in range(3):
            out = run([
                str(exe), "bench", str(plm), "--tokens",
                ",".join(map(str, tokens[:8])), "--steps", str(steps),
                "--warmup", str(warmup),
            ]).stdout.strip()
            kv: dict[str, float | int] = {}
            for part in out.split():
                key, value = part.split("=", 1)
                kv[key] = float(value) if key in ("seconds", "tokens_per_second") else int(value)
            runs.append(kv)
        tps = sorted(r["tokens_per_second"] for r in runs)
        return {
            "name": name,
            "model_label": (
                "trained byte-level TinyStories demo (464k params, val loss recorded "
                "in models/palimpsest-tiny-stories/README.md), desktop CPU timing"
            ),
            "config": cfg.to_dict(),
            "params": model.num_parameters(),
            "state_bytes": model.state_bytes(),
            "info": info,
            "model_file_bytes": plm.stat().st_size,
            "prompt_tokens": len(tokens),
            "stream_logits_max_abs_diff": max_diff,
            "stream_logits_mean_abs_diff": mean_diff,
            "stream_logits_argmax_agreement": argmax_agree,
            "greedy_generation_identical": c_gen == py_gen,
            "greedy_generation_tokens": len(c_gen),
            **extra,
            "bench": {
                "steps": steps,
                "warmup": warmup,
                "runs": runs,
                "median_tokens_per_second": tps[1],
                "min_tokens_per_second": tps[0],
                "max_tokens_per_second": tps[2],
                "note": (
                    f"single-thread {info.get('simd', '?')} C on desktop CPU, "
                    f"{'int8' if quantize else 'fp32'} weights, logits included; "
                    "not a phone timing"
                ),
            },
        }


if __name__ == "__main__":
    raise SystemExit(main())
