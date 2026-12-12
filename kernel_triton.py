"""Fused Triton kernel for the chunked gated delta-rule forward pass.

The recurrence, one token at a time:

    S_t = a_t * S_{t-1} + b_t * (v_t - a_t * S_{t-1} k_t) k_t^T
    y_t = S_t q_t

The chunked form solves the within-chunk writes as one unit-lower-triangular
system. The usual implementation calls `torch.linalg.solve_triangular` on the
host and materialises C x C tiles in eager PyTorch. This kernel keeps the whole
chunk on the device:

  * the C x C inverse is built with a Neumann series that terminates exactly,
    because the strictly-lower-triangular A satisfies A^C = 0:
        (I + A)^-1 = I - A + A^2 - ... + (-A)^(C-1)
  * only the inter-chunk state is sequential; one program owns one (batch,
    head) stream and loops over chunks holding S in registers
  * no T x T matrix is ever created, so memory is O(C^2 + D^2) per program

Validated against the PyTorch reference in Triton's CPU interpreter
(`TRITON_INTERPRET=1`), which means correctness is tested on machines without a
GPU. GPU throughput is measured by `kernel_bench.py` when CUDA is available.

Layout: q, k, v are (N, T, D) contiguous with N = batch * heads; a, b are
(N, T); the final state is (N, D, D).

Usage:
    from kernel_triton import chunk_delta_triton
    out, S = chunk_delta_triton(q, k, v, a, b, C=16)

Run:  python kernel_triton.py
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - machines without Triton
    triton = None
    tl = None
    HAS_TRITON = False

from chunked_delta_torch import chunk_delta as _chunk_delta_ref

if HAS_TRITON:

    @triton.jit
    def _delta_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        a_ptr,
        b_ptr,
        o_ptr,
        s_ptr,
        T,
        D: tl.constexpr,
        C: tl.constexpr,
        NT: tl.constexpr,
    ):
        pid = tl.program_id(0)
        q_ptr += pid * T * D
        k_ptr += pid * T * D
        v_ptr += pid * T * D
        o_ptr += pid * T * D
        a_ptr += pid * T
        b_ptr += pid * T

        offs_d = tl.arange(0, D)
        offs_c = tl.arange(0, C)
        eye = tl.where(offs_c[:, None] == offs_c[None, :], 1.0, 0.0)
        lower = offs_c[:, None] > offs_c[None, :]
        incl = offs_c[:, None] >= offs_c[None, :]

        S = tl.zeros((D, D), dtype=tl.float32)

        for c in range(NT):
            t0 = c * C
            offs_t = t0 + offs_c
            m_t = offs_t < T
            mq = m_t[:, None]

            q = tl.load(
                q_ptr + offs_t[:, None] * D + offs_d[None, :], mask=mq, other=0.0
            )
            k = tl.load(
                k_ptr + offs_t[:, None] * D + offs_d[None, :], mask=mq, other=0.0
            )
            v = tl.load(
                v_ptr + offs_t[:, None] * D + offs_d[None, :], mask=mq, other=0.0
            )
            a = tl.load(a_ptr + offs_t, mask=m_t, other=1.0)
            b = tl.load(b_ptr + offs_t, mask=m_t, other=0.0)

            loga = tl.log(tl.maximum(a, 1e-6))
            g = tl.cumsum(loga, axis=0)
            gam = tl.exp(g)
            ratio = tl.exp(g[:, None] - g[None, :])
            ratio = tl.where(incl, ratio, 0.0)

            kk = tl.dot(k, tl.trans(k))
            L = kk * ratio * lower
            A = -(b[:, None] * L)

            # (I + A)^-1 = I + A + A^2 + ... with A = -diag(b)L (nilpotent).
            Tinv = eye
            for _ in tl.static_range(1, C):
                Tinv = eye + tl.dot(A, Tinv)

            rhs = b[:, None] * (v - gam[:, None] * tl.dot(k, tl.trans(S)))
            Dm = tl.dot(Tinv, rhs)

            qk = tl.dot(q, tl.trans(k)) * ratio
            out = gam[:, None] * tl.dot(q, tl.trans(S)) + tl.dot(qk, Dm)
            tl.store(
                o_ptr + offs_t[:, None] * D + offs_d[None, :], out, mask=mq
            )

            g_last = tl.sum(loga)
            w = tl.exp(g_last - g)
            S = tl.exp(g_last) * S + tl.dot(tl.trans(Dm), k * w[:, None])

        tl.store(s_ptr + pid * D * D + offs_d[:, None] * D + offs_d[None, :], S)


def _as_streams(q, k, v, a, b):
    if q.dim() == 4:
        n, h, t, d = q.shape
        q = q.reshape(n * h, t, d)
        k = k.reshape(n * h, t, d)
        v = v.reshape(n * h, t, d)
        a = a.reshape(n * h, t)
        b = b.reshape(n * h, t)
    return q, k, v, a, b


def _pad(t, c):
    pad = (-t) % c
    if pad == 0:
        return None
    return pad


def _run_kernel(q, k, v, a, b, c):
    n, t, d = q.shape
    if d < 16 or c < 16:
        raise ValueError("D and C must be >= 16 for tl.dot")
    pad = _pad(t, c)
    if pad:
        q = torch.nn.functional.pad(q, (0, 0, 0, pad))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad))
        v = torch.nn.functional.pad(v, (0, 0, 0, pad))
        a = torch.nn.functional.pad(a, (0, pad), value=1.0)
        b = torch.nn.functional.pad(b, (0, pad), value=0.0)
    tp = q.shape[1]
    out = torch.empty_like(q)
    state = torch.empty((n, d, d), device=q.device, dtype=torch.float32)
    _delta_fwd_kernel[(n,)](
        q, k, v, a, b, out, state, tp, D=d, C=c, NT=tp // c
    )
    return out[:, :t], state


class _ChunkDeltaTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, a, b, c):
        out, state = _run_kernel(q, k, v, a, b, c)
        ctx.save_for_backward(q, k, v, a, b)
        ctx.c = c
        return out, state

    @staticmethod
    def backward(ctx, grad_out, grad_state):
        q, k, v, a, b = ctx.saved_tensors
        with torch.enable_grad():
            leaves = [x.detach().requires_grad_(True) for x in (q, k, v, a, b)]
            out, state = _chunk_delta_ref(*leaves, C=ctx.c)
            if grad_out is None:
                grad_out = torch.zeros_like(out)
            if grad_state is None:
                grad_state = torch.zeros_like(state)
            torch.autograd.backward((out, state), (grad_out, grad_state))
        return (*[x.grad for x in leaves], None)


def chunk_delta_triton(q, k, v, a, b, c: int = 16):
    """Drop-in for `chunked_delta_torch.chunk_delta` with a fused forward.

    Backward reuses the reference path, so gradients are exact but not faster
    yet; the forward is the fused kernel. Inputs must be float32.
    """
    if not HAS_TRITON:
        raise RuntimeError("Triton is not installed")
    q, k, v, a, b = _as_streams(q, k, v, a, b)
    for x in (q, k, v, a, b):
        if x.dtype != torch.float32:
            raise TypeError("kernel_triton expects float32 inputs")
    return _ChunkDeltaTriton.apply(q, k, v, a, b, c)


def main() -> None:
    torch.manual_seed(0)
    B, T, D = 2, 37, 16
    q = torch.nn.functional.normalize(torch.randn(B, T, D), dim=-1).contiguous()
    k = torch.nn.functional.normalize(torch.randn(B, T, D), dim=-1).contiguous()
    v = torch.randn(B, T, D).contiguous()
    a = (torch.rand(B, T) * 0.1 + 0.9).contiguous()
    b = (torch.rand(B, T) * 0.9 + 0.1).contiguous()

    out_ref, s_ref = _chunk_delta_ref(q, k, v, a, b, C=16)
    out, s = chunk_delta_triton(q, k, v, a, b, c=16)
    err = (out - out_ref).abs().max().item()
    serr = (s - s_ref).abs().max().item()
    print(f"T={T} (not divisible by C=16)  out_err={err:.2e}  state_err={serr:.2e}")
    assert err < 2e-4 and serr < 2e-4, (err, serr)

    q.requires_grad_(True)
    out, _ = chunk_delta_triton(q, k, v, a, b, c=16)
    out.sum().backward()
    print("grad finite:", torch.isfinite(q.grad).all().item())
    print("DONE")


if __name__ == "__main__":
    main()
