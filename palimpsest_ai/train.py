"""A small, dependency-free training loop for Palimpsest.

This is deliberately close to a `transformers` example: build a config, build a
model, call `model(input_ids, labels=input_ids)`, step AdamW.  It adds the
things a real run needs (byte-level text, AMP, warmup/cosine, gradient clipping,
checkpointing, validation) without hiding the model behind another abstraction.

Typical use::

    python -m palimpsest_ai.train --data tinystories.txt --preset base \\
        --steps 2000 --seq-len 1024 --batch-size 8

On a 24 GB consumer card the `base` preset at `seq-len 1024`, `batch-size 8`
uses a few GB and trains the 7.3M real-text arm.  On CPU, use `--preset tiny`
and a short run.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .config import PalimpsestConfig
from .model import PalimpsestForCausalLM

PRESETS = {
    # d_model, n_layer, n_head, d_ff
    "tiny": (128, 2, 4, 512),
    "base": (384, 4, 6, 1536),
    "longdoc": (448, 4, 7, 1792),
}


def pick_device(preferred: str = "auto") -> torch.device:
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device, requested: str = "auto") -> torch.dtype:
    if requested == "fp32":
        return torch.float32
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.float16
    # CPU auto stays fp32: it is the portable choice and avoids a surprise
    # slowdown on machines without fast bf16 kernels.
    return torch.float32


def load_text(path: str, limit_chars: int = 0) -> str:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text[:limit_chars] if limit_chars else text


def load_hf_text(name: str, limit_chars: int = 0) -> str:
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise SystemExit(
            "loading a Hugging Face dataset needs the `datasets` package: pip install datasets"
        ) from exc
    ds = load_dataset(name, split="train")
    parts: list[str] = []
    total = 0
    for row in ds:
        piece = row.get("text") or row.get("story") or ""
        parts.append(piece)
        total += len(piece)
        if limit_chars and total >= limit_chars:
            break
    text = "\n".join(parts)
    return text[:limit_chars] if limit_chars else text


def make_config(args: argparse.Namespace) -> PalimpsestConfig:
    d_model, n_layer, n_head, d_ff = PRESETS[args.preset]
    kwargs = dict(
        vocab_size=256,
        d_model=args.d_model or d_model,
        n_layer=args.n_layer or n_layer,
        n_head=args.n_head or n_head,
        d_ff=args.d_ff or d_ff,
        rule=args.rule,
        chunk_size=args.chunk_size,
        use_write_selector=not args.no_selector,
        use_position_embeddings=args.positions,
        max_position_embeddings=max(args.seq_len, args.max_positions),
        retention_gate_bias=args.retention_gate_bias,
        write_gate_bias=args.write_gate_bias,
    )
    return PalimpsestConfig(**kwargs)


@dataclass
class Batch:
    inputs: torch.Tensor
    targets: torch.Tensor


class ByteCorpus:
    """Contiguous UTF-8 bytes with random-crop sampling for LM training."""

    def __init__(self, text: str) -> None:
        raw = text.encode("utf-8", errors="replace")
        self.tokens = torch.frombuffer(bytearray(raw), dtype=torch.uint8)

    def __len__(self) -> int:
        return int(self.tokens.numel())

    def split(self, val_fraction: float) -> tuple[ByteCorpus, ByteCorpus]:
        cut = int(len(self) * (1.0 - val_fraction))
        train = ByteCorpus.__new__(ByteCorpus)
        val = ByteCorpus.__new__(ByteCorpus)
        train.tokens = self.tokens[:cut]
        val.tokens = self.tokens[cut:]
        return train, val

    def sample(
        self,
        batch_size: int,
        seq_len: int,
        generator: torch.Generator,
    ) -> Batch:
        if len(self) <= seq_len + 1:
            raise ValueError(f"corpus has {len(self)} bytes, need more than seq_len={seq_len}")
        starts = torch.randint(0, len(self) - seq_len - 1, (batch_size,), generator=generator)
        # A Python loop over B is fine here (B is 1..64) and keeps the corpus a
        # single flat tensor instead of B views with autograd-visible slicing.
        windows = [self.tokens[int(s) : int(s) + seq_len + 1].long() for s in starts]
        x = torch.stack(windows)
        # `PalimpsestForCausalLM` shifts labels internally, exactly like a
        # transformers causal LM.  Pass the same ids for both; the extra byte
        # at the end provides the final target.
        inputs = x[:, :-1]
        return Batch(inputs=inputs, targets=inputs)


def cosine_lr(step: int, total: int, warmup: int, base_lr: float) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def evaluate(
    model: PalimpsestForCausalLM,
    corpus: ByteCorpus,
    seq_len: int,
    batch_size: int,
    batches: int,
    device: torch.device,
    generator: torch.Generator,
) -> float:
    was_training = model.training
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for _ in range(max(1, batches)):
            batch = corpus.sample(batch_size, seq_len, generator)
            batch.inputs = batch.inputs.to(device)
            batch.targets = batch.targets.to(device)
            loss = model(batch.inputs, labels=batch.targets).loss
            total += float(loss)
            count += 1
    model.train(was_training)
    return total / max(1, count)


def save_run(
    model: PalimpsestForCausalLM,
    out_dir: str,
    step: int,
    best_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir)
    state = {
        "step": step,
        "best_loss": best_loss,
        "model_config": model.config.to_dict(),
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, os.path.join(out_dir, "trainer_state.pt"))


def train(args: argparse.Namespace) -> PalimpsestForCausalLM:
    device = pick_device(args.device)
    dtype = pick_dtype(device, args.dtype)
    if device.type == "cpu" and dtype == torch.float16:
        raise SystemExit("fp16 training is not supported on CPU; use fp32 or bf16")
    use_amp = dtype in (torch.float16, torch.bfloat16)
    grad_scaler_device = "cuda" if device.type == "cuda" else "cpu"
    scaler_enabled = use_amp and dtype == torch.float16 and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):  # torch >= 2.3
        scaler = torch.amp.GradScaler(grad_scaler_device, enabled=scaler_enabled)
    else:  # pragma: no cover - torch 2.1 / 2.2
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    if args.hf_dataset:
        text = load_hf_text(args.hf_dataset, args.chars)
    elif args.data:
        text = load_text(args.data, args.chars)
    else:
        raise SystemExit("pass --data FILE or --hf-dataset NAME")

    corpus = ByteCorpus(text)
    train_corpus, val_corpus = corpus.split(args.val_fraction)
    print(f"bytes: {len(corpus):,} (train {len(train_corpus):,}, val {len(val_corpus):,})")
    print(f"device: {device}  dtype: {dtype}  amp: {use_amp}")

    config = make_config(args)
    torch.manual_seed(args.seed)
    model = PalimpsestForCausalLM(config).to(device)
    if args.compile:
        model = torch.compile(model)  # type: ignore[assignment]

    raw_model = getattr(model, "_orig_mod", model)
    print(
        f"model: {config.d_model}d x {config.n_layer} layers, "
        f"{raw_model.num_parameters():,} params, "
        f"state {raw_model.state_bytes() / 1024:.1f} KiB "
        f"({config.rule}, chunk {config.chunk_size})"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    if args.resume:
        state_path = os.path.join(args.resume, "trainer_state.pt")
        if os.path.exists(state_path):
            state = torch.load(state_path, map_location=device, weights_only=False)
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
            args.start_step = int(state.get("step", 0))
            print(f"resumed at step {args.start_step}")

    generator = torch.Generator().manual_seed(args.seed)
    tokens_per_step = args.batch_size * args.seq_len
    best = float("inf")
    started = time.time()
    running = 0.0
    window_steps = 0

    for step in range(args.start_step, args.steps):
        lr = cosine_lr(step, args.steps, args.warmup, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        micro = max(1, args.grad_accum)
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(micro):
            batch = train_corpus.sample(args.batch_size, args.seq_len, generator)
            batch.inputs = batch.inputs.to(device, non_blocking=True)
            batch.targets = batch.targets.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=dtype if use_amp else torch.float32,
                enabled=use_amp,
            ):
                loss = model(batch.inputs, labels=batch.targets).loss
            step_loss += loss.detach().item() / micro
            scaler.scale(loss / micro).backward()

        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running += step_loss
        window_steps += 1

        if (step + 1) % args.log_every == 0 or step == args.start_step:
            avg = running / max(1, window_steps)
            elapsed = time.time() - started
            tps = (step + 1 - args.start_step) * tokens_per_step / max(elapsed, 1e-9)
            extra = ""
            if device.type == "cuda":
                extra = f"  peak {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
            print(
                f"step {step + 1:>6}/{args.steps}  loss {avg:.4f}  "
                f"lr {lr:.2e}  {tps:,.0f} tok/s{extra}"
            )
            running = 0.0
            window_steps = 0

        if (
            args.eval_every
            and len(val_corpus) > args.seq_len + 1
            and (step + 1) % args.eval_every == 0
        ):
            loss = evaluate(
                model,
                val_corpus,
                args.seq_len,
                args.eval_batch_size,
                args.eval_batches,
                device,
                generator,
            )
            print(f"  val loss {loss:.4f}")
            if loss < best and args.out:
                best = loss
                save_run(raw_model, args.out, step + 1, best, optimizer)

    if len(val_corpus) > args.seq_len + 1:
        final = evaluate(
            model,
            val_corpus,
            args.seq_len,
            args.eval_batch_size,
            args.eval_batches,
            device,
            generator,
        )
        print(f"final val loss {final:.4f}")
    else:
        final = best
    if args.out:
        save_run(raw_model, args.out, args.steps, min(best, final), optimizer)
        print(f"saved to {args.out}")
    return model


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a byte-level Palimpsest LM on a text file.")
    data = p.add_mutually_exclusive_group()
    data.add_argument("--data", help="UTF-8 text file")
    data.add_argument("--hf-dataset", help="Hugging Face dataset name, e.g. roneneldan/TinyStories")
    p.add_argument("--preset", choices=sorted(PRESETS), default="base")
    p.add_argument("--chars", type=int, default=20_000_000, help="limit corpus characters")
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--rule", choices=["hebbian", "delta", "gated-delta"], default="hebbian")
    p.add_argument("--no-selector", action="store_true")
    p.add_argument("--positions", action="store_true")
    p.add_argument("--max-positions", type=int, default=8192)
    p.add_argument("--d-model", type=int, default=0)
    p.add_argument("--n-layer", type=int, default=0)
    p.add_argument("--n-head", type=int, default=0)
    p.add_argument("--d-ff", type=int, default=0)
    p.add_argument("--retention-gate-bias", type=float, default=None)
    p.add_argument("--write-gate-bias", type=float, default=None)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--out", default="")
    p.add_argument("--resume", default="")
    p.add_argument("--start-step", type=int, default=0, help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
