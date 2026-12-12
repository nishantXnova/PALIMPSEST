"""Benchmark the chunked delta kernel against the scan and dense attention.

    python kernel_bench.py            # CPU: scan vs chunked (+ SDPA)
    python kernel_bench.py --gpu      # CUDA: adds the fused Triton kernel

What is measured:
  * tokens/second for the forward pass at several sequence lengths;
  * peak device memory where the platform exposes it;
  * the state/KV arithmetic at 1M tokens, so the memory claim is explicit.

The Triton kernel only runs on CUDA, or in `TRITON_INTERPRET=1` mode (slow, but
correct). This harness never reports an interpreter timing as a GPU number:
interpreter runs are labelled and excluded from the speed table.

Run it in Colab with a T4 for the real numbers.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from chunked_delta_torch import chunk_delta, scan_delta

try:
    from kernel_triton import HAS_TRITON, chunk_delta_triton
except ImportError:  # pragma: no cover
    HAS_TRITON = False
    chunk_delta_triton = None


def make_inputs(n, t, d, device="cpu", dtype=torch.float32):
    g = torch.Generator(device="cpu").manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(n, t, d, generator=g), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(n, t, d, generator=g), dim=-1)
    v = torch.randn(n, t, d, generator=g)
    a = torch.rand(n, t, generator=g) * 0.1 + 0.9
    b = torch.rand(n, t, generator=g) * 0.9 + 0.1
    return [x.to(device=device, dtype=dtype).contiguous() for x in (q, k, v, a, b)]


def timeit(fn, warmup=1, iters=3):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def peak_mb(fn):
    if not torch.cuda.is_available():
        return None
    torch.cuda.reset_peak_memory_stats()
    fn()
    return torch.cuda.max_memory_allocated() / 2**20


def sdpa(q, k, v, d):
    n, t, _ = q.shape
    heads = n
    qq = q.reshape(1, heads, t, d)
    kk = k.reshape(1, heads, t, d)
    vv = v.reshape(1, heads, t, d)
    return F.scaled_dot_product_attention(qq, kk, vv, is_causal=True)


def run(device, lengths, n=4, d=64):
    rows = []
    for t in lengths:
        q, k, v, a, b = make_inputs(n, t, d, device)
        arms = [
            ("scan", lambda q=q, k=k, v=v, a=a, b=b: scan_delta(q, k, v, a, b)),
            (
                "chunked",
                lambda q=q, k=k, v=v, a=a, b=b: chunk_delta(q, k, v, a, b, C=64),
            ),
        ]
        if device == "cuda" and HAS_TRITON:
            arms.append(
                (
                    "triton",
                    lambda q=q, k=k, v=v, a=a, b=b: chunk_delta_triton(
                        q, k, v, a, b, c=16
                    ),
                )
            )
        if t <= 4096:
            arms.append(
                ("sdpa", lambda q=q, k=k, v=v, d=d: sdpa(q, k, v, d))
            )
        base = None
        for name, fn in arms:
            secs = timeit(fn, warmup=1, iters=1 if name == "sdpa" else 3)
            tps = n * t / secs
            if name == "scan":
                base = tps
            rows.append((name, t, tps, tps / base if base else 1.0, peak_mb(fn)))
    return rows


def print_rows(rows, device):
    print(f"\n  device: {device}  (tokens/s for the forward pass)")
    print("  arm        T      tok/s     vs scan   peak MB")
    for name, t, tps, rel, peak in rows:
        peak_s = f"{peak:8.0f}" if peak is not None else "       -"
        print(f"  {name:<8} {t:>6}  {tps:>10.0f}  {rel:>8.2f}x {peak_s}")


def memory_arithmetic(d=64, t=1_048_576):
    state = d * d * 4  # bytes, fp32, one head
    kv = 2 * t * d * 2  # K and V, fp16, one head
    print(
        f"\n  state vs KV at {t:,} tokens, one head, d={d}:"
        f"\n    state  {state / 2**20:>10.2f} KiB"
        f"\n    KV     {kv / 2**20:>10.2f} MiB  ({kv / state:,.0f}x)"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--d", type=int, default=64)
    args = ap.parse_args()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    if args.gpu and device != "cuda":
        print("CUDA is not available; running the CPU table instead.")
    lengths = [256, 1024, 4096] if device == "cpu" else [1024, 4096, 16384]
    if device == "cpu":
        print(
            "CPU table. The Triton kernel is validated in interpreter mode by"
            "\n`python kernel_triton.py`; its throughput requires CUDA."
        )
    print_rows(run(device, lengths, d=args.d), device)
    memory_arithmetic(d=args.d)

    if device == "cuda" and not HAS_TRITON:
        print("\n  Triton is not installed, so the fused arm was skipped.")
    if device == "cpu":
        print(
            "\n  For the real comparison run this in Colab on a T4:"
            "\n    pip install triton-windows   # or `pip install triton` on Linux"
            "\n    python kernel_bench.py --gpu"
        )


if __name__ == "__main__":
    main()
