"""Measure Palimpsest throughput, memory, and state size on this machine.

    python examples/bench.py --preset tiny --seq-lens 512,1024 --train
    python examples/bench.py --preset base --seq-lens 1024 --batch-size 2
    python examples/bench.py --preset longdoc --stream-tokens 1048576

The last command is the interesting one: the fast-weight state stays at 448 KiB
regardless of how many tokens are streamed, while a KV cache for the same model
grows linearly with the stream.  The comparison column is arithmetic, not a
measured dense run.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM
from palimpsest_ai.train import PRESETS, pick_device, pick_dtype


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def timed(fn, device: torch.device, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        fn()
    synchronize(device)
    started = time.perf_counter()
    for _ in range(iters):
        fn()
    synchronize(device)
    return (time.perf_counter() - started) / iters


def peak_gib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**30


def make_config(args) -> PalimpsestConfig:
    d_model, n_layer, n_head, d_ff = PRESETS[args.preset]
    return PalimpsestConfig(
        d_model=args.d_model or d_model,
        n_layer=args.n_layer or n_layer,
        n_head=args.n_head or n_head,
        d_ff=args.d_ff or d_ff,
        chunk_size=args.chunk_size,
        rule=args.rule,
        use_write_selector=not args.no_selector,
    )


def kv_cache_bytes(config: PalimpsestConfig, tokens: int, elem_bytes: int = 2) -> int:
    """K and V for every layer at fp16/bf16, no GQA."""
    return 2 * config.n_layer * tokens * config.d_model * elem_bytes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=sorted(PRESETS), default="tiny")
    p.add_argument("--seq-lens", default="512,1024")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--stream-tokens", type=int, default=8192)
    p.add_argument("--stream-chunk", type=int, default=128)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--rule", choices=["hebbian", "delta", "gated-delta"], default="hebbian")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--train", action="store_true", help="also measure forward+backward")
    p.add_argument("--d-model", type=int, default=0)
    p.add_argument("--n-layer", type=int, default=0)
    p.add_argument("--n-head", type=int, default=0)
    p.add_argument("--d-ff", type=int, default=0)
    p.add_argument("--no-selector", action="store_true")
    args = p.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(device, args.dtype)
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    use_amp = dtype != torch.float32

    config = make_config(args)
    torch.manual_seed(0)
    model = PalimpsestForCausalLM(config).to(device)
    model.eval()

    state_kib = model.state_bytes() / 1024
    print(
        f"palimpsest {args.preset}: {config.d_model}d x {config.n_layer} layers x "
        f"{config.n_head} heads, {model.num_parameters():,} params"
    )
    print(
        f"device {device} · dtype {dtype} · chunk {config.chunk_size} · "
        f"rule {config.rule} · state {state_kib:.1f} KiB"
    )
    print()

    def autocast():
        return torch.autocast(
            device_type=device.type,
            dtype=dtype,
            enabled=use_amp,
        )

    if args.train:
        print(f"{'T':>7} {'fwd tok/s':>12} {'fwd+bwd tok/s':>15} {'peak GiB':>10}")
        model.train()
        for text in args.seq_lens.split(","):
            T = int(text.strip())
            x = torch.randint(0, 256, (args.batch_size, T), device=device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            def forward_only(x=x):
                with torch.no_grad(), autocast():
                    model(x)

            def step(x=x):
                with autocast():
                    loss = model(x, labels=x).loss
                loss.backward()
                model.zero_grad(set_to_none=True)

            fwd = timed(forward_only, device)
            bwd = timed(step, device)
            peak = peak_gib(device)
            peak_text = f"{peak:.2f}" if peak is not None else "-"
            tok = args.batch_size * T
            print(f"{T:>7,} {tok / fwd:>12,.0f} {tok / bwd:>15,.0f} {peak_text:>10}")
        print()
    else:
        print(f"{'T':>7} {'tok/s':>12}")
        for text in args.seq_lens.split(","):
            T = int(text.strip())
            x = torch.randint(0, 256, (args.batch_size, T), device=device)

            def forward_only(x=x):
                with torch.no_grad(), autocast():
                    model(x)

            seconds = timed(forward_only, device)
            print(f"{T:>7,} {args.batch_size * T / seconds:>12,.0f}")
        print()

    # Streaming: one call per chunk, carried state.
    if config.rule != "hebbian":
        print("streaming is implemented for the Hebbian write only; skipping.")
        return
    model.eval()
    chunk = min(args.stream_chunk, config.chunk_size * 4)
    total = args.stream_tokens
    state = model.init_state(1, device)
    x = torch.randint(0, 256, (1, chunk), device=device)
    started = time.perf_counter()
    seen = 0
    with torch.no_grad(), autocast():
        while seen < total:
            n = min(chunk, total - seen)
            _, state = model.stream(x[:, :n], state)
            seen += n
    synchronize(device)
    seconds = time.perf_counter() - started
    print(
        f"streamed {total:,} tokens in {seconds:.2f}s "
        f"({total / max(seconds, 1e-9):,.0f} tok/s), "
        f"state {state.memory_bytes() / 1024:.1f} KiB"
    )
    kv = kv_cache_bytes(config, total)
    print(
        f"same tokens as a KV cache (fp16, no GQA): {kv / 2**30:.2f} GiB "
        f"({kv / max(1, state.memory_bytes()):,.0f}x the Palimpsest state)"
    )


if __name__ == "__main__":
    main()
