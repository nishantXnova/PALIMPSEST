"""One-command hardware check for a consumer or datacenter GPU.

    python examples/gpu_check.py --device cuda --dtype bf16
    python examples/gpu_check.py --device cuda --dtype fp16 --preset base
    python examples/gpu_check.py --stream-tokens 1048576

It checks that the exact streaming path agrees with the full forward on *this*
device, that a training step produces finite gradients, and that the state does
not grow after a long stream.  Exit code 0 means all checks passed.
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

FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}{('  ' + detail) if detail else ''}")
    if not condition:
        FAILURES.append(name)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--preset", choices=sorted(PRESETS), default="base")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--stream-tokens", type=int, default=65536)
    p.add_argument("--stream-chunk", type=int, default=1024)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument(
        "--rule",
        choices=["hebbian", "delta", "gated-delta"],
        default="hebbian",
    )
    args = p.parse_args()

    device = pick_device(args.device)
    dtype = pick_dtype(device, args.dtype)
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.float32
    use_amp = dtype != torch.float32

    print(f"torch {torch.__version__} · device {device} · dtype {dtype}")
    if device.type == "cuda":
        print(
            f"gpu {torch.cuda.get_device_name(device)} · "
            f"capability {torch.cuda.get_device_capability(device)} · "
            f"bf16 {torch.cuda.is_bf16_supported()}"
        )

    d_model, n_layer, n_head, d_ff = PRESETS[args.preset]
    config = PalimpsestConfig(
        d_model=d_model,
        n_layer=n_layer,
        n_head=n_head,
        d_ff=d_ff,
        chunk_size=args.chunk_size,
        rule=args.rule,
    )
    torch.manual_seed(0)
    # Keep fp32 master weights and use autocast, which is how the trainer runs.
    # Casting the weights themselves is checked separately below.
    model = PalimpsestForCausalLM(config).to(device)
    print(f"model {model.num_parameters():,} params · state {model.state_bytes() / 1024:.1f} KiB")

    def autocast():
        return torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp)

    # 1. full vs streaming, exact on this device
    x = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device)
    half = args.seq_len // 2
    model.eval()
    with torch.no_grad(), autocast():
        full = model(x).logits
        a, state = model.stream(x[:, :half], None)
        b, state = model.stream(x[:, half:], state)
        streamed = torch.cat([a, b], dim=1)
        diff = (full - streamed).abs().max().item()
    # Compare against the magnitude of the logits: bf16/fp16 carry ~3/4
    # decimal digits, so an absolute 1e-5 bound is only meaningful in fp32.
    scale = max(1.0, full.float().abs().max().item())
    tol = (1e-5 if dtype == torch.float32 else 1e-2) * scale
    check("stream == full forward", diff <= tol, f"max |diff| {diff:.2e} <= {tol:.1e}")

    # 2. training step and finite gradients (AMP + scaler where needed)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler_device = "cuda" if device.type == "cuda" else "cpu"
    scaler_enabled = use_amp and dtype == torch.float16 and device.type == "cuda"
    if hasattr(torch.amp, "GradScaler"):  # torch >= 2.3
        scaler = torch.amp.GradScaler(scaler_device, enabled=scaler_enabled)
    else:  # pragma: no cover - torch 2.1 / 2.2
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    with autocast():
        loss = model(x, labels=x).loss
    if scaler_enabled:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    finite = all(torch.isfinite(g).all().item() for g in grads)
    check("training step finite", torch.isfinite(loss).item() and finite, f"loss {loss.item():.3f}")
    optimizer.zero_grad(set_to_none=True)
    del grads
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2b. the parameter-dtype path used by `model.half()` / `.bfloat16()`
    if dtype != torch.float32:
        cast = PalimpsestForCausalLM(config).to(device).to(dtype).eval()
        with torch.no_grad():
            cast_logits = cast(x[:, : min(64, args.seq_len)]).logits
        check(
            "cast weights finite",
            torch.isfinite(cast_logits.float()).all().item(),
            f"dtype {cast_logits.dtype}",
        )
        del cast, cast_logits
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. throughput at the training length
    model.eval()
    with torch.no_grad():
        for _ in range(2):
            with autocast():
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(5):
            with autocast():
                model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = (time.perf_counter() - started) / 5
    tokens = args.batch_size * args.seq_len
    print(f"  forward {tokens / seconds:,.0f} tok/s at T={args.seq_len:,}")

    # 4. constant state over a long stream
    state = model.init_state(args.batch_size, device)
    before = state.memory_bytes()
    chunk = torch.randint(0, 256, (args.batch_size, args.stream_chunk), device=device)
    started = time.perf_counter()
    seen = 0
    with torch.no_grad():
        while seen < args.stream_tokens:
            n = min(args.stream_chunk, args.stream_tokens - seen)
            with autocast():
                _, state = model.stream(chunk[:, :n], state)
            seen += n
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    check(
        "state does not grow",
        state.memory_bytes() == before,
        f"{before / 1024:.1f} KiB after {seen:,} tokens",
    )
    print(f"  stream {seen / seconds:,.0f} tok/s")
    if device.type == "cuda":
        print(f"  peak allocated {torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB")

    if FAILURES:
        print(f"\nFAILED: {', '.join(FAILURES)}")
        raise SystemExit(1)
    print("\nall checks passed on this device")


if __name__ == "__main__":
    main()
