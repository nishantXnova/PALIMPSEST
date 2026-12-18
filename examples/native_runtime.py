"""Export a model and run it with the dependency-free C native runtime.

    python examples/native_runtime.py                    # tiny random model demo
    python examples/native_runtime.py --model-dir runs/base --steps 500
    python examples/native_runtime.py \
        --plm models/palimpsest-tiny-stories/model-int8.plm \
        --talk "Once upon a time" --max-new 200

The first form demonstrates the edge path end to end on CPU: portable PALMDL1
export, compiling the single-file C runtime, logit parity with PyTorch
token-by-token streaming, greedy-generation parity, ``PALSTS1`` state hand-off
in both directions, and a single-thread native decode timing.  The default
model is randomly initialised to keep the demo quick; pass ``--model-dir`` for
a trained ``save_pretrained`` checkpoint.

``--plm`` runs an already-exported portable model with the native runtime only
(no PyTorch import path needed for inference); ``--talk PROMPT`` streams text
with the in-C byte tokenizer and sampler.  Bundled demo model:
``models/palimpsest-tiny-stories/model-int8.plm`` (464k parameters, trained on
TinyStories; see its README for quality and limits).  It is a desktop-CPU
demo, not a phone timing.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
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


def find_compiler(explicit: str | None) -> str | None:
    if explicit:
        return shutil.which(explicit) or (explicit if Path(explicit).exists() else None)
    for name in ("cc", "gcc", "clang"):
        found = shutil.which(name)
        if found:
            return found
    return None


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}"
        )
    return proc


def parse_tokens(text: str) -> list[int]:
    return [int(part) for part in text.split(",") if part.strip()]


def compile_native(compiler: str, out_path: Path) -> None:
    run(
        [
            compiler,
            "-O3",
            "-std=c11",
            *(["-pthread"] if os.name != "nt" else []),
            "-o",
            str(out_path),
            str(ROOT / "palimpsest_ai" / "c" / "palimpsest.c"),
            str(ROOT / "palimpsest_ai" / "c" / "palimpsest_cli.c"),
            "-lm",
        ]
    )


def native_talk(exe: Path, plm: Path, args: argparse.Namespace) -> None:
    proc = subprocess.run(
        [
            str(exe),
            "talk",
            str(plm),
            "--text",
            args.talk,
            "--max-new",
            str(args.max_new),
            "--temperature",
            str(args.temperature),
            "--top-k",
            str(args.top_k),
            "--top-p",
            str(args.top_p),
            "--seed",
            str(args.seed),
        ],
        capture_output=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"native talk failed:\n{proc.stderr.decode('utf-8', 'replace')}")
    print("native talk output:")
    print(proc.stdout.decode("utf-8", errors="replace"))


def run_plm_mode(args: argparse.Namespace, compiler: str) -> int:
    plm = Path(args.plm)
    if not plm.is_file():
        print(f"model file not found: {plm}", file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory(prefix="pal-native-") as tmp:
        exe = Path(tmp) / ("palimpsest_cli.exe" if os.name == "nt" else "palimpsest_cli")
        compile_native(compiler, exe)
        info = run([str(exe), "info", str(plm)]).stdout
        print(f"model: {plm} ({plm.stat().st_size / 1e6:.2f} MB)")
        print("native info:")
        for line in info.strip().splitlines():
            print(f"  {line}")
        if args.talk:
            native_talk(exe, plm, args)
        bench_tokens = args.tokens or ",".join(
            str(b) for b in (args.talk or "The lamp was ").encode("utf-8")[:8]
        )
        bench = run(
            [
                str(exe),
                "bench",
                str(plm),
                "--tokens",
                bench_tokens,
                "--steps",
                str(args.steps),
                "--warmup",
                "16",
            ]
        ).stdout.strip()
        print(f"native dev-CPU decode: {bench}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", help="a save_pretrained checkpoint directory")
    ap.add_argument("--plm", help="run an existing PALMDL1 file (no Python parity step)")
    ap.add_argument("--tokens", help="comma-separated token ids (default: byte prompt)")
    ap.add_argument("--talk", help="prompt text for native byte-tokenizer generation")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quantize", choices=("fp32", "int8"), default="fp32")
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--steps", type=int, default=200, help="benchmark decode steps")
    ap.add_argument("--cc", help="C compiler (default: cc/gcc/clang on PATH)")
    args = ap.parse_args()
    if args.plm and args.model_dir:
        ap.error("use either --plm or --model-dir, not both")

    compiler = find_compiler(args.cc)
    if not compiler:
        print("No C compiler found (need cc, gcc, or clang).", file=sys.stderr)
        return 2

    if args.plm:
        return run_plm_mode(args, compiler)

    if args.model_dir:
        model = PalimpsestForCausalLM.from_pretrained(args.model_dir).eval()
        label = f"loaded checkpoint {args.model_dir}"
    else:
        torch.manual_seed(0)
        cfg = PalimpsestConfig(
            vocab_size=256,
            d_model=128,
            n_layer=2,
            n_head=4,
            d_ff=512,
            chunk_size=64,
            rule="hebbian",
        )
        model = PalimpsestForCausalLM(cfg).eval()
        label = "tiny random-weight model (API/parity demo, not trained)"
    tok = ByteTokenizer()
    if args.tokens:
        prompt = parse_tokens(args.tokens)
    else:
        prompt = tok.encode("The lamp was still on when she came home.")[:32]
    if not prompt:
        raise SystemExit("prompt is empty")
    for t in prompt:
        if not 0 <= t < model.config.vocab_size:
            raise SystemExit(f"token {t} out of range for vocab {model.config.vocab_size}")

    print(f"model: {label}")
    print(
        f"  params={model.num_parameters():,}  "
        f"state={model.state_bytes() / 1024:.1f} KiB  "
        f"rule={model.config.rule}  vocab={model.config.vocab_size}"
    )

    with tempfile.TemporaryDirectory(prefix="pal-native-") as tmp:
        tmp_path = Path(tmp)
        plm = tmp_path / "model.plm"
        exe = tmp_path / ("palimpsest_cli.exe" if os.name == "nt" else "palimpsest_cli")
        if args.quantize == "int8":
            model.save_portable(plm, quantize="int8")
            model = loads_portable(plm.read_bytes()).eval()
        else:
            model.save_portable(plm)
        compile_native(compiler, exe)
        print(f"compiled: {os.path.basename(exe)} ({plm.stat().st_size / 1e6:.2f} MB model file)")

        info = run([str(exe), "info", str(plm)]).stdout
        print("native info:")
        for line in info.strip().splitlines():
            print(f"  {line}")

        # 1) per-token logits parity against PyTorch streaming
        raw = tmp_path / "logits.f32"
        run(
            [
                str(exe),
                "logits",
                str(plm),
                "--tokens",
                ",".join(map(str, prompt)),
                "--out",
                str(raw),
                "--state-out",
                str(tmp_path / "after_prompt.palstate"),
            ]
        )
        c_logits = np.fromfile(raw, dtype=np.float32).reshape(len(prompt), model.config.vocab_size)
        with torch.no_grad():
            st = None
            py = []
            for t in prompt:
                lg, st = model.stream(torch.tensor([[t]]), st)
                py.append(lg[0, 0].numpy())
        py_logits = np.stack(py)
        max_diff = float(np.max(np.abs(c_logits - py_logits)))
        agree = float(np.mean(c_logits.argmax(-1) == py_logits.argmax(-1)))
        print(
            f"logits parity over {len(prompt)} streamed tokens: "
            f"max|diff|={max_diff:.2e}  argmax agreement={agree:.3f}"
        )

        # 2) greedy generation parity (same prompt, same token count)
        gen = run(
            [
                str(exe),
                "generate",
                str(plm),
                "--tokens",
                ",".join(map(str, prompt)),
                "--max-new",
                str(args.max_new),
            ]
        ).stdout.strip()
        c_gen = parse_tokens(gen)
        with torch.no_grad():
            py_gen = model.generate(
                torch.tensor([prompt]), max_new_tokens=args.max_new, do_sample=False
            )[0].tolist()
        print(
            f"greedy generation parity: {'identical' if c_gen == py_gen else 'DIFFERS'}"
            f" ({len(c_gen)} tokens)"
        )
        if max(c_gen) < 256:
            print("  tokens:", ", ".join(map(str, c_gen[:32])))
            print("  bytes :", repr(tok.decode(c_gen)))

        # 3) state hand-off C -> Python and continuation parity
        handoff_path = tmp_path / "after_prompt.palstate"
        handoff = PalimpsestState.load(handoff_path)
        with torch.no_grad():
            ref_more, st_after = model.stream(torch.tensor([[prompt[-1]]]), handoff)
        raw2 = tmp_path / "more.f32"
        run(
            [
                str(exe),
                "logits",
                str(plm),
                "--tokens",
                str(prompt[-1]),
                "--out",
                str(raw2),
                "--state-in",
                str(handoff_path),
            ]
        )
        c_more = np.fromfile(raw2, dtype=np.float32).reshape(1, model.config.vocab_size)
        handoff_diff = float(np.max(np.abs(c_more - ref_more[0].numpy())))
        print(
            f"PALSTS1 handoff: Python loaded C state at position "
            f"{handoff.position_offset}, continuation max|diff|={handoff_diff:.2e}"
        )

        # 4) native decode timing (single-thread compiled kernel; not a phone benchmark)
        bench = run(
            [
                str(exe),
                "bench",
                str(plm),
                "--tokens",
                ",".join(map(str, prompt[:8])),
                "--steps",
                str(args.steps),
                "--warmup",
                "16",
            ]
        ).stdout.strip()
        print(f"native dev-CPU decode: {bench}")
        if args.talk:
            native_talk(exe, plm, args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
