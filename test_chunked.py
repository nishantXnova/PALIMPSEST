"""Numerical + gradient + speed tests for the chunked Palimpsest kernel.

Run:  python test_chunked.py

Checks
  1. NumPy chunked kernel == NumPy reference scan (y and final state),
     for random shapes, T not divisible by the chunk, and extreme gates.
  2. ChunkedLinearAttn == LinearAttn on CPU: same state_dict, outputs,
     and parameter gradients.
  3. The delta-rule fallback is bit-identical to the reference scan.
  4. Forward+backward speed at T=256 / 512.
"""

import time

import numpy as np
import torch

from chunked_linear_attn import (
    ChunkedLinearAttn,
    chunked_linear_attention_np,
    scan_linear_attention_np,
)
from t4_experiment import LinearAttn


def rel(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = max(1e-8, np.abs(b).max())
    return np.abs(a - b).max() / denom


def test_numpy():
    rng = np.random.default_rng(0)
    fails = 0
    cases = [
        (2, 2, 64, 16, 64, 1.0, 1.0),
        (1, 1, 1, 8, 4, 1.0, 1.0),
        (3, 2, 7, 5, 4, 1.0, 1.0),     # T not divisible by chunk
        (2, 4, 33, 16, 8, 1.0, 1.0),
        (2, 2, 100, 8, 16, 0.99, 0.5),  # strong retention
        (2, 2, 100, 8, 16, 0.01, 1.0),  # fast forgetting
        (2, 2, 257, 8, 64, 0.999, 0.9),
    ]
    for B, H, T, D, C, gmax, wmax in cases:
        q = rng.standard_normal((B, H, T, D)).astype(np.float32)
        k = rng.standard_normal((B, H, T, D)).astype(np.float32)
        v = rng.standard_normal((B, H, T, D)).astype(np.float32)
        g = (rng.random((B, H, T)) * gmax).astype(np.float32)
        w = (rng.random((B, H, T)) * wmax).astype(np.float32)

        y_ref, S_ref = scan_linear_attention_np(q, k, v, g, w)
        y_ch, S_ch = chunked_linear_attention_np(q, k, v, g, w, chunk=C)
        ey, es = rel(y_ch, y_ref), rel(S_ch, S_ref)
        ok = ey < 2e-4 and es < 2e-4
        fails += not ok
        print(f"  np B{B} H{H} T{T:3d} D{D:2d} C{C:2d} g<={gmax:<6} "
              f"y_err={ey:.2e} S_err={es:.2e} {'ok' if ok else 'FAIL'}")
    assert fails == 0, f"{fails} NumPy cases failed"
    print("  NumPy chunked == scan\n")


def _pair(d, h, delta=False):
    torch.manual_seed(1)
    ref = LinearAttn(d, h, delta=delta).eval()
    torch.manual_seed(999)
    ch = ChunkedLinearAttn(d, h, delta=delta).eval()
    ch.load_state_dict(ref.state_dict())        # must be interchangeable
    return ref, ch


def test_torch_forward():
    fails = 0
    for d, h in [(16, 4), (64, 4)]:
        for T in [1, 7, 16, 33, 64, 100]:
            for C in [1, 4, 8, 16, 64]:
                if C > 32 and T < C:
                    continue
                ref, ch = _pair(d, h)
                ch.chunk = C
                gen = torch.Generator().manual_seed(T * 100 + C)
                x = torch.randn(2, T, d, generator=gen)
                with torch.no_grad():
                    yr = ref(x)
                    yc = ch(x)
                err = (yc - yr).abs().max().item() / max(1e-8, yr.abs().max().item())
                ok = err < 5e-4
                fails += not ok
                if not ok or (T == 33 and C in (8, 16)):
                    print(f"  torch d{d} T{T:3d} C{C:2d} err={err:.2e} "
                          f"{'ok' if ok else 'FAIL'}")
    assert fails == 0, f"{fails} torch forward cases failed"
    print("  torch chunked == scan (forward)\n")


def test_torch_backward():
    fails = 0
    for d, h, T, C in [(16, 4, 17, 8), (32, 4, 64, 16), (64, 8, 100, 32)]:
        ref, ch = _pair(d, h)
        ch.chunk = C
        gen = torch.Generator().manual_seed(T + C)
        x = torch.randn(2, T, d, generator=gen)
        target = torch.randn(2, T, d, generator=gen)

        losses = []
        for model in (ref, ch):
            model.zero_grad(set_to_none=True)
            loss = ((model(x) - target) ** 2).mean()
            loss.backward()
            losses.append(loss.item())
            model._grads = {n: p.grad.clone() for n, p in model.named_parameters()}

        dl = abs(losses[0] - losses[1]) / max(1e-8, abs(losses[0]))
        worst = max(
            (ref._grads[n] - ch._grads[n]).abs().max().item()
            / max(1e-8, ref._grads[n].abs().max().item())
            for n in ref._grads
        )
        ok = dl < 1e-3 and worst < 5e-3
        fails += not ok
        print(f"  torch d{d} T{T:3d} C{C:2d} loss_err={dl:.2e} "
              f"grad_err={worst:.2e} {'ok' if ok else 'FAIL'}")
    assert fails == 0, f"{fails} torch backward cases failed"
    print("  torch chunked == scan (backward)\n")


def test_delta_fallback():
    ref, ch = _pair(32, 4, delta=True)
    ch.chunk = 8
    x = torch.randn(2, 50, 32, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        d = (ch(x) - ref(x)).abs().max().item()
    print(f"  delta fallback max|diff|={d:.2e} {'ok' if d == 0 else 'FAIL'}")
    assert d == 0
    print("  delta path is the exact reference scan\n")


def test_chunked_delta_rules():
    fails = 0
    counts = []
    for rule in ("delta", "gated-delta"):
        torch.manual_seed(2)
        ref = LinearAttn(32, 4, rule=rule).eval()
        ch = ChunkedLinearAttn(32, 4, chunk=8, rule=rule).eval()
        ch.load_state_dict(ref.state_dict())
        counts.append(sum(p.numel() for p in ch.parameters()))
        x = torch.randn(2, 19, 32, generator=torch.Generator().manual_seed(7))

        outputs, grads = [], []
        for model in (ref, ch):
            model.zero_grad(set_to_none=True)
            y = model(x)
            y.square().mean().backward()
            outputs.append(y.detach())
            grads.append({n: p.grad.clone() for n, p in model.named_parameters()
                          if p.grad is not None})

        out_err = (outputs[0] - outputs[1]).abs().max().item()
        grad_err = max(
            (grads[0][n] - grads[1][n]).abs().max().item()
            for n in grads[0]
        )
        ok = out_err < 2e-4 and grad_err < 2e-3
        fails += not ok
        print(f"  {rule:11} output_err={out_err:.2e} grad_err={grad_err:.2e} "
              f"{'ok' if ok else 'FAIL'}")
    assert fails == 0, f"{fails} chunked delta rules failed"
    counts.append(sum(
        p.numel() for p in ChunkedLinearAttn(32, 4, rule="hebbian").parameters()
    ))
    assert len(set(counts)) == 1, f"delta ablations differ in parameter count: {counts}"
    print("  chunked delta rules == sequential scans (forward/backward)\n")


def test_fp16_overflow_guard():
    """fp16 q.k on future pairs used to overflow to inf, then inf*0 -> NaN.

    The intra-chunk products are now fp32, so a trained-magnitude (here a
    deliberately extreme) q/k keeps the whole chunk finite.  The test first
    asserts the case really does overflow a raw fp16 einsum, then asserts the
    kernel's output and state stay finite.
    """
    d, h, C = 256, 4, 16
    dh = d // h
    attn = ChunkedLinearAttn(d, h, chunk=C).eval()
    B = 2
    q = torch.full((B, h, C, dh), 40.0, dtype=torch.float16)
    k = torch.full((B, h, C, dh), 40.0, dtype=torch.float16)
    v = torch.ones((B, h, C, dh), dtype=torch.float16)

    raw16 = torch.einsum("bhcd,bhjd->bhcj", q, k)
    assert torch.isinf(raw16).any(), "case is not extreme enough to overflow fp16"

    kp = torch.cat([torch.zeros(B, h, 1, dh, dtype=torch.float16),
                    k[:, :, :-1]], dim=2)
    g = torch.full((B, h, C), 0.999, dtype=torch.float32)
    w = torch.full((B, h, C), 0.5, dtype=torch.float32)
    S = torch.zeros(B, h, dh, dh, dtype=torch.float32)
    y, S2 = attn._chunk_forward(q, k, v, kp, g, w, S)
    assert torch.isfinite(y).all(), "fp16 intra-chunk produced a non-finite output"
    assert torch.isfinite(S2).all(), "fp16 chunk produced a non-finite state"

    # Reproduce the AMP path on CPU.  `.float()` alone is not enough: autocast
    # re-casts einsum/matmul inputs to fp16 at dispatch, which is what let the
    # T4 read overflow after the first "fp32" fix.
    qg = q.float().clone().requires_grad_(True)
    kg = k.float().clone().requires_grad_(True)
    vg = v.float().clone().requires_grad_(True)
    kpg = torch.cat([torch.zeros(B, h, 1, dh), kg[:, :, :-1]], dim=2)
    with torch.autocast("cpu", dtype=torch.float16):
        y_amp, S_amp = attn._chunk_forward(qg, kg, vg, kpg, g, w, S)
    assert torch.isfinite(y_amp).all(), "AMP recast the fp32 chunk to fp16"
    assert torch.isfinite(S_amp).all(), "AMP recast the fp32 state update"
    # Training calls backward outside the autocast block.  Running it inside
    # would re-cast the *backward* matmuls too, which is a different path.
    (y_amp.float().square().mean() + S_amp.float().square().mean()).backward()
    assert torch.isfinite(qg.grad).all(), "AMP chunk backward produced a bad grad"
    assert torch.isfinite(kg.grad).all(), "AMP chunk backward produced a bad grad"
    assert torch.isfinite(vg.grad).all(), "AMP chunk backward produced a bad grad"
    print("  fp16 overflow guard under AMP (q.k > 65504 stays finite): ok\n")


def test_read_overflow_guard():
    """The unnormalised read can exceed fp16; the projection must survive.

    A 1e6-magnitude read must stay finite in both the output and the gradient,
    and the scaled projection must match the plain fp32 projection for normal
    magnitudes.  The read is rescaled by its per-token RMS so the GEMM can run
    on tensor cores; the custom backward makes that exact.
    """
    d, h, C = 32, 2, 8
    attn = ChunkedLinearAttn(d, h, chunk=C)
    B, T, dh = 2, 5, d // h
    x = torch.zeros(B, T, d)
    y = torch.full((B, h, T, dh), 1e6, requires_grad=True)
    flat = y.transpose(1, 2).reshape(B, T, d)

    raw = torch.nn.functional.linear(flat.half(), attn.o.weight.half())
    assert not torch.isfinite(raw).all(), "case is not extreme enough"

    with torch.autocast("cpu", dtype=torch.float16):
        out = attn._out_proj(y, x)
    assert out.dtype == torch.float32, f"output projection ran in {out.dtype}"
    assert torch.isfinite(out).all(), "scaled output projection overflowed"
    out.sum().backward()
    assert torch.isfinite(y.grad).all(), "no finite gradient through _out_proj"

    # Exactness for a normal-magnitude read (no autocast -> fp32 path).
    y2 = torch.randn(B, h, T, dh, requires_grad=True)
    ref = torch.nn.functional.linear(
        y2.transpose(1, 2).reshape(B, T, d), attn.o.weight)
    got = attn._out_proj(y2, x)
    rel = (got - ref).abs().max().item() / max(1e-8, ref.abs().max().item())
    assert rel < 1e-6, f"scaled projection is not exact in fp32: {rel:.2e}"
    print("  read overflow guard (1e6 read stays finite; fp32 exact): ok\n")


def test_delta_autocast_guard():
    """The chunked WY solve must also stay fp32 under AMP."""
    from chunked_delta_torch import chunk_delta

    B, T, dk, dv = 2, 16, 8, 8
    q = torch.full((B, T, dk), 1e-3)
    k = torch.full((B, T, dk), 100.0)
    v = torch.ones(B, T, dv)
    a = torch.ones(B, T)
    b = torch.full((B, T), 1e-5)

    # K @ K^T = 8 * 100^2 = 80,000, above the fp16 max; the tiny write keeps
    # the fp32 solve itself well-conditioned.
    raw = k @ k.transpose(1, 2)
    assert torch.isinf(raw.half()).any(), "case is not extreme enough"

    with torch.autocast("cpu", dtype=torch.float16):
        y, S = chunk_delta(q, k, v, a, b, C=8)
    assert torch.isfinite(y).all(), "AMP recast the delta solve to fp16"
    assert torch.isfinite(S).all(), "AMP recast the delta state update"
    print("  delta solve under AMP (K.K > 65504 stays finite): ok\n")


def test_rope_baseline():
    from t4_experiment import LM, apply_rope
    q = torch.tensor([[[[1.0, 2.0, 3.0, 4.0],
                        [5.0, 6.0, 7.0, 8.0]]]])
    q_rot, _ = apply_rope(q, q)
    c1, s1 = torch.cos(torch.tensor(1.0)), torch.sin(torch.tensor(1.0))
    c2, s2 = torch.cos(torch.tensor(0.01)), torch.sin(torch.tensor(0.01))
    expected = torch.tensor([[
        [5 * c1 - 6 * s1, 6 * c1 + 5 * s1,
         7 * c2 - 8 * s2, 8 * c2 + 7 * s2]
    ]])
    assert torch.allclose(q_rot[0, 0, 1], expected[0, 0], atol=1e-6)

    model = LM(vocab=32, d=32, h=4, n_layer=1, dff=64, kind="softmax",
               max_T=64, use_pos=False, rope=True)
    x = torch.randint(0, 32, (2, 17))
    y = model(x)
    assert y.shape == (2, 17, 32)
    assert torch.isfinite(y).all()


def test_stream():
    """Streaming in arbitrary pieces must equal the full sequence."""
    fails = 0
    for d, h, T in [(16, 4, 33), (32, 4, 100), (64, 8, 17)]:
        ref, ch = _pair(d, h)
        ch.chunk = 8
        x = torch.randn(2, T, d, generator=torch.Generator().manual_seed(T))
        with torch.no_grad():
            y_full = ch(x)
            cuts = sorted({0, 1, 3, 5, T // 2, T - 2, T})
            cuts = [c for c in cuts if 0 <= c <= T]
            y_parts, state = [], None
            for a, b in zip(cuts[:-1], cuts[1:], strict=True):
                if b > a:
                    y, state = ch.forward_stream(x[:, a:b], state)
                    y_parts.append(y)
            y_stream = torch.cat(y_parts, dim=1)
        err = (y_stream - y_full).abs().max().item() / max(
            1e-8, y_full.abs().max().item())
        ok = err < 5e-4
        fails += not ok
        print(f"  stream d{d} T{T:3d} cuts={cuts} err={err:.2e} "
              f"{'ok' if ok else 'FAIL'}")
    assert fails == 0
    print("  streaming == full forward\n")


def test_lm_stream():
    """A multi-layer LM streamed in pieces must equal its full forward."""
    from t4_experiment import LM
    torch.manual_seed(0)
    model = LM(vocab=32, d=32, h=4, n_layer=2, dff=64, kind="linear",
               max_T=256, chunk=8, use_pos=False).eval()
    x = torch.randint(0, 32, (2, 41),
                      generator=torch.Generator().manual_seed(7))
    with torch.no_grad():
        y_full = model(x)
        parts, states = [], None
        for a, b in [(0, 5), (5, 17), (17, 41)]:
            y, states = model.forward_stream(x[:, a:b], states,
                                             last_only=False)
            parts.append(y)
        y_stream = torch.cat(parts, dim=1)
        _, _ = model.forward_stream(x, None, return_logits=False)
    err = (y_stream - y_full).abs().max().item() / max(
        1e-8, y_full.abs().max().item())
    print(f"  LM stream err={err:.2e} {'ok' if err < 5e-4 else 'FAIL'}")
    assert err < 5e-4
    print("  LM streaming == full forward\n")


def bench():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    d, h, B = 128, 8, 4

    def run(model, x, target):
        model.zero_grad(set_to_none=True)
        ((model(x) - target) ** 2).mean().backward()
        return model

    for T in (256, 512):
        x = torch.randn(B, T, d)
        target = torch.randn(B, T, d)

        ref, ch = _pair(d, h)
        ch.chunk = 64
        for model in (ref, ch):
            run(model, x, target)                   # warmup
        t0 = time.time()
        for _ in range(3):
            run(ref, x, target)
        t_ref = (time.time() - t0) / 3
        t0 = time.time()
        for _ in range(3):
            run(ch, x, target)
        t_ch = (time.time() - t0) / 3
        print(f"  T={T:4d}  scan {t_ref*1000:7.1f} ms  chunked {t_ch*1000:7.1f} ms  "
              f"speedup {t_ref/t_ch:5.1f}x")
    print()


if __name__ == "__main__":
    print("1. NumPy oracle")
    test_numpy()
    print("2. PyTorch forward equivalence")
    test_torch_forward()
    print("3. PyTorch backward equivalence")
    test_torch_backward()
    print("4. Delta-rule fallback")
    test_delta_fallback()
    print("5. Chunked delta-rule ablations")
    test_chunked_delta_rules()
    print("6. fp16 overflow guard")
    test_fp16_overflow_guard()
    print("6b. Read overflow guard")
    test_read_overflow_guard()
    print("6c. Delta solve AMP guard")
    test_delta_autocast_guard()
    print("7. RoPE baseline")
    test_rope_baseline()
    print("8. Streaming equivalence")
    test_stream()
    test_lm_stream()
    print("9. CPU speed (forward+backward)")
    bench()
    print("ALL TESTS PASSED")
