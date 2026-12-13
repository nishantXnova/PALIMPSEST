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


def _build_lm(args, fast, device, max_T, delta=True, use_pos=True):
    from t4_experiment import LM

    return LM(
        256,
        args.model_d,
        args.model_h,
        args.model_layers,
        args.model_dff,
        "linear",
        delta=delta,
        max_T=max_T,
        chunk=args.chunk,
        use_pos=use_pos,
        rule="delta" if delta else "hebbian",
        fast=fast,
    ).to(device)


def model_step_bench(model, T, B, device, amp, iters=3):
    """Time a real LM training step: forward, backward, AdamW, scaler."""
    from t4_experiment import autocast_ctx, make_scaler, peak_mb

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = make_scaler(amp and device == "cuda")
    x = torch.randint(0, 256, (B, T), device=device)
    y = torch.randint(0, 256, (B, T), device=device)

    def step():
        with autocast_ctx(amp and device == "cuda"):
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    # Warm up (allocator, cuDNN autotune, AMP caches).
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    step()
    step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    secs = (time.perf_counter() - t0) / iters
    return B * T / secs, secs * 1e3, peak_mb(device)


def model_masked_step_bench(model, T, B, device, amp, frac=0.01, iters=3):
    """Training step that scores only `frac` of positions (long-doc task)."""
    from t4_experiment import autocast_ctx, make_scaler, peak_mb

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = make_scaler(amp and device == "cuda")
    x = torch.randint(0, 256, (B, T), device=device)
    y = torch.randint(0, 256, (B, T), device=device)
    n_score = max(1, int(T * frac))
    if frac >= 1.0:
        mask = None
    else:
        mask = torch.zeros(B, T, dtype=torch.bool, device=device)
        mask[:, :n_score] = True

    def step():
        with autocast_ctx(amp and device == "cuda"):
            if mask is None:
                loss = F.cross_entropy(
                    model(x).reshape(-1, 256), y.reshape(-1))
            else:
                logits = model(x, head_mask=mask)
                loss = F.cross_entropy(logits, y[mask])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    step()
    step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    secs = (time.perf_counter() - t0) / iters
    return B * T / secs, secs * 1e3, peak_mb(device), n_score / T


def model_ingest_bench(model, T, B, device, state_only=True, chunk=None):
    """Time constant-memory ingest (forward only, head skipped)."""
    from t4_experiment import peak_mb

    x = torch.randint(0, 256, (B, T), device=device)
    with torch.no_grad():
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model.forward_stream(
            x, None, return_logits=False, state_only=state_only, chunk=chunk)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        secs = time.perf_counter() - t0
        peak = peak_mb(device)
    return B * T / secs, secs * 1e3, peak


def run_model_bench(args, device):
    amp = args.amp
    train_T, train_B, ingest_T = args.T, args.batch, args.ingest_T
    print(
        f"\n  model: d={args.model_d} h={args.model_h} "
        f"layers={args.model_layers} dff={args.model_dff} "
        f"chunk={args.chunk}")
    if not args.ingest_only:
        train_rows = []
        masked_rows = []
        model = _build_lm(args, True, device, max_T=train_T, delta=True)
        tps, ms, peak = model_step_bench(
            model, train_T, train_B, device, amp)
        train_rows.append(("fast", tps, ms, peak))
        for mode, frac in (("full", 1.0), ("masked", args.head_frac)):
            tps, ms, peak, _ = model_masked_step_bench(
                model, train_T, train_B, device, amp, frac=frac)
            masked_rows.append((mode, tps, ms, peak))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model = _build_lm(args, False, device, max_T=train_T, delta=True)
        tps, ms, peak = model_step_bench(
            model, train_T, train_B, device, amp)
        train_rows.append(("legacy", tps, ms, peak))
        del model

        print(
            f"  training step: B={train_B} T={train_T} "
            f"amp={'on' if amp and device == 'cuda' else 'off'}")
        print("  path      tok/s    step ms   peak MB")
        for name, tps, ms, peak in train_rows:
            peak_s = f"{peak:8.0f}" if peak is not None else "       -"
            print(f"  {name:<8} {tps:>10.0f}  {ms:>8.1f} {peak_s}")

        print(
            f"\n  long-doc head mask: score {args.head_frac:.0%} of positions "
            f"(fast path)")
        print("  mode       tok/s    step ms   peak MB")
        for mode, tps, ms, peak in masked_rows:
            peak_s = f"{peak:8.0f}" if peak is not None else "       -"
            print(f"  {mode:<8} {tps:>10.0f}  {ms:>8.1f} {peak_s}")

    print(
        "\n  ingest (forward only, head skipped, B=1; Hebbian stream path):")
    print("  path     mode    chunk       T     tok/s   wall ms   peak MB")
    for name, fast in (("fast", True), ("legacy", False)):
        model = _build_lm(
            args, fast, device, max_T=args.chunk, delta=False, use_pos=False)
        for mode, state_only in (("state", True), ("full", False)):
            t_mode = ingest_T if state_only else args.full_ingest_T
            chunks = [args.chunk]
            if state_only and args.ingest_chunk != args.chunk:
                chunks.append(args.ingest_chunk)
            for ck in chunks:
                tps, ms, peak = model_ingest_bench(
                    model, t_mode, 1, device, state_only=state_only,
                    chunk=ck)
                peak_s = f"{peak:8.0f}" if peak is not None else "       -"
                print(
                    f"  {name:<7} {mode:<7} {ck:>5} {t_mode:>7} "
                    f"{tps:>10.0f} {ms:>9.0f} {peak_s}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return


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
    ap.add_argument("--model", action="store_true",
                    help="benchmark a full LM training step and ingest")
    ap.add_argument("--amp", action="store_true",
                    help="fp16 autocast for the model benchmark (CUDA)")
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ingest-T", type=int, default=1 << 20)
    ap.add_argument("--full-ingest-T", type=int, default=1 << 14,
                    help="shorter T for the full (non-state-only) ingest row")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--ingest-chunk", type=int, default=128,
                    help="state-only ingest chunk; last block has no C x C "
                         "term, others trade intra work for fewer launches")
    ap.add_argument("--model-d", type=int, default=448)
    ap.add_argument("--model-h", type=int, default=7)
    ap.add_argument("--model-layers", type=int, default=4)
    ap.add_argument("--model-dff", type=int, default=1792)
    ap.add_argument("--head-frac", type=float, default=0.01,
                    help="fraction of positions scored in the masked step")
    ap.add_argument("--ingest-only", action="store_true",
                    help="skip the training-step table")
    args = ap.parse_args()

    device = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    if args.gpu and device != "cuda":
        print("CUDA is not available; running the CPU table instead.")
    if args.model:
        # The 1M ingest path is only affordable on a GPU; keep CPU quick.
        if device == "cpu" and args.ingest_T > (1 << 14):
            args.ingest_T = 1 << 14
        run_model_bench(args, device)
        return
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
