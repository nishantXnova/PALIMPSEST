"""Measure parity, state hand-off and decode speed of the native C runtime.

Builds ``palimpsest_ai/c`` with the system C compiler, exports random-weight
Hebbian models to ``PALMDL1``, and compares the native runtime against a PyTorch
fp32 reference on the same machine:

* per-token logits parity (C streaming vs. one-shot PyTorch forward, which is
  checked equal to token-by-token ``stream`` in the test suite);
* greedy generation token-by-token parity;
* ``PALSTS1`` state hand-off C -> Python and Python -> C;
* single-thread native decode throughput for 300 steps.

This is a desktop-CPU engineering benchmark of an untrained model.  It is not
a phone benchmark, not a quality result, and not a comparison with dense
attention.  Pass ``--out FILE`` to write the JSON used in
``evidence/native_runtime_2026-12-15/results.json``.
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


def measure(
    exe: Path,
    name: str,
    cfg: PalimpsestConfig,
    prompt_bytes: str,
    steps: int,
    warmup: int,
    max_new: int,
) -> dict:
    torch.manual_seed(0)
    print(f"[{name}] building model and prompt", flush=True)
    model = PalimpsestForCausalLM(cfg).eval()
    tokens = [t for t in ByteTokenizer().encode(prompt_bytes) if t < cfg.vocab_size]
    tokens = tokens[:64]
    assert tokens
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        plm = td / "model.plm"
        model.save_portable(plm)
        info = dict(
            line.split("=")
            for line in run([str(exe), "info", str(plm)]).stdout.strip().splitlines()
        )

        # 1) C streaming logits vs one-shot PyTorch fp32 forward.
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
            py_logits = model(torch.tensor([tokens])).logits[0].numpy()
        print(f"[{name}] reference forward done", flush=True)
        max_diff = float(np.max(np.abs(c_logits - py_logits)))
        mean_diff = float(np.mean(np.abs(c_logits - py_logits)))
        argmax_agree = float(np.mean(c_logits.argmax(-1) == py_logits.argmax(-1)))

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
            py_gen = model.generate(
                torch.tensor([tokens]), max_new_tokens=max_new, do_sample=False
            )[0].tolist()
        print(f"[{name}] reference generate done", flush=True)

        # 3) C state -> Python continuation logits.
        probe = [tokens[-1], tokens[0], tokens[len(tokens) // 2]]
        handoff = PalimpsestState.load(state_path)
        with torch.no_grad():
            py_cont, _ = model.stream(torch.tensor([probe]), handoff)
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
            _, py_state = model.stream(torch.tensor([tokens]), None)
        print(f"[{name}] reference stream state done", flush=True)
        py_state_path = td / "py.palstate"
        py_state.save(py_state_path)
        with torch.no_grad():
            py_expected, _ = model.stream(torch.tensor([probe]), py_state)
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
            "info": {k: int(v) for k, v in info.items()},
            "model_file_bytes": plm.stat().st_size,
            "prompt_tokens": len(tokens),
            "stream_logits_max_abs_diff": max_diff,
            "stream_logits_mean_abs_diff": mean_diff,
            "stream_logits_argmax_agreement": argmax_agree,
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
                    "single-thread scalar C on a desktop CPU with random "
                    "weights; logits included; not a phone timing"
                ),
            },
        }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="write JSON results to this path")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=32)
    ap.add_argument("--max-new", type=int, default=12)
    args = ap.parse_args()

    torch.set_num_threads(1)
    compiler = find_compiler()
    version = subprocess.run(
        [compiler, "--version"], capture_output=True, text=True
    ).stdout.splitlines()[0]
    with tempfile.TemporaryDirectory(prefix="pal-native-bench-") as tmp:
        exe = Path(tmp) / ("palimpsest_cli.exe" if os.name == "nt" else "palimpsest_cli")
        run(
            [
                compiler,
                "-O3",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Werror",
                "-o",
                str(exe),
                str(ROOT / "palimpsest_ai" / "c" / "palimpsest.c"),
                str(ROOT / "palimpsest_ai" / "c" / "palimpsest_cli.c"),
                "-lm",
            ]
        )
        print("compiled native runtime", flush=True)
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
                "All timings are desktop CPU, single-thread native C runtime; "
                "no phone measurement and no model quality claim (weights are "
                "the model init for each config)."
            ),
            "runs": [
                measure(
                    exe,
                    "default_config_7.3M",
                    PalimpsestConfig(),
                    "The lamp was still on when she came home. She put the key on the table.",
                    args.steps,
                    args.warmup,
                    args.max_new,
                ),
                measure(
                    exe,
                    "tiny_demo_464k",
                    PalimpsestConfig(
                        vocab_size=256,
                        d_model=128,
                        n_layer=2,
                        n_head=4,
                        d_ff=512,
                        chunk_size=64,
                        rule="hebbian",
                    ),
                    "The lamp was ",
                    args.steps,
                    args.warmup,
                    args.max_new,
                ),
            ],
        }
    text = json.dumps(results, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    for r in results["runs"]:
        print(
            f"{r['name']}: max|diff|={r['stream_logits_max_abs_diff']:.3g} "
            f"argmax={r['stream_logits_argmax_agreement']:.3f} "
            f"gen_identical={r['greedy_generation_identical']} "
            f"c_to_py={r['handoff_c_state_to_python_max_abs_diff']:.3g} "
            f"py_to_c={r['handoff_python_state_to_c_max_abs_diff']:.3g} "
            f"median_tps={r['bench']['median_tokens_per_second']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
