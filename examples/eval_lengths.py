"""Evaluate a saved Palimpsest checkpoint at several context lengths.

    python examples/eval_lengths.py --model runs/base --data tinystories.txt \\
        --lengths 256,1024,2048,4096,8192 --batches 8

The model has no position table by default, so lengths beyond the training
window are valid.  `--stream` additionally measures the constant-memory path.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsest_ai import PalimpsestForCausalLM
from palimpsest_ai.train import ByteCorpus, pick_device


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--lengths", default="256,1024,2048,4096,8192")
    p.add_argument("--batches", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stream", action="store_true")
    args = p.parse_args()

    device = pick_device(args.device)
    model = PalimpsestForCausalLM.from_pretrained(args.model, map_location=device)
    model.to(device).eval()
    text = Path(args.data).read_text(encoding="utf-8", errors="replace")
    corpus = ByteCorpus(text)
    _, val = corpus.split(args.val_fraction)
    gen = torch.Generator().manual_seed(args.seed)

    print(
        f"{model.num_parameters():,} params · state {model.state_bytes() / 1024:.1f} KiB · {device}"
    )
    print(f"{'tokens':>8} {'val loss':>10}")
    with torch.no_grad():
        for text_len in args.lengths.split(","):
            T = int(text_len.strip())
            total = 0.0
            for _ in range(args.batches):
                batch = val.sample(args.batch_size, T, gen)
                loss = model(batch.inputs.to(device), labels=batch.inputs.to(device)).loss
                total += loss.item()
            print(f"{T:>8,} {total / args.batches:>10.4f}")

        if args.stream:
            state = model.init_state(1, device)
            x = torch.randint(0, model.config.vocab_size, (1, 128), device=device)
            started = time.perf_counter()
            for _ in range(64):
                _, state = model.stream(x, state)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            seconds = time.perf_counter() - started
            print(
                f"\nstreamed 8,192 tokens at {8192 / seconds:,.0f} tok/s; "
                f"state {state.memory_bytes() / 1024:.1f} KiB"
            )


if __name__ == "__main__":
    main()
