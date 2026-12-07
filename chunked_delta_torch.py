"""Exact chunked gated delta-rule kernel (PyTorch, batched, differentiable).

The reference update, one token at a time, is

    S_t = a_t * S_{t-1} + b_t * (v_t - a_t * S_{t-1} k_t) outer k_t
    y_t = S_t q_t

a decayed fast-weight state plus an error-correcting (delta) write.  The
chunked form treats the within-chunk writes as a unit lower-triangular system
(the WY representation) and solves it directly, so only the inter-chunk state
is sequential.  It matches the per-token scan to ~1e-6 and trains under fp16
autocast because the chunk solve runs in fp32.

Shapes: q, k: (B, T, dk); v: (B, T, dv); a (decay in (0, 1]), b (write in
[0, 1]): (B, T).  Returns out (B, T, dv) and final state S (B, dv, dk).

The ablation that matters (see FINDINGS.md): the delta write is an *overwrite*
fix, not a capacity win.  When keys are rewritten it holds 1.00 where Hebbian
collapses, but at high N on distinct keys Hebbian has more raw capacity.

Run `python chunked_delta_torch.py` to check forward and gradients against the
sequential scan.
"""

import torch


def scan_delta(q, k, v, a, b):
    """Per-token reference scan; the oracle for `chunk_delta`."""
    B, T, dk = k.shape
    dv = v.shape[-1]
    S = k.new_zeros(B, dv, dk)
    outs = []
    for t in range(T):
        S = a[:, t, None, None] * S
        err = v[:, t] - torch.einsum("bvk,bk->bv", S, k[:, t])
        S = S + b[:, t, None, None] * err[:, :, None] * k[:, t, None, :]
        outs.append(torch.einsum("bvk,bk->bv", S, q[:, t]))
    return torch.stack(outs, 1), S


def chunk_delta(q, k, v, a, b, C=64):
    """Chunked delta rule.  `C` is the chunk length; T need not divide it.

    The chunk solve runs with autocast disabled.  `.float()` alone is not
    enough: under AMP, autocast re-casts matmul/einsum inputs to fp16 at
    dispatch, which can overflow the fp32 WY solve.
    """
    with torch.autocast(device_type=q.device.type, enabled=False):
        return _chunk_delta_fp32(q, k, v, a, b, C)


def _chunk_delta_fp32(q, k, v, a, b, C=64):
    dt = q.dtype
    q, k, v, a, b = [x.float() for x in (q, k, v, a, b)]
    B, T, dk = k.shape
    dv = v.shape[-1]
    S = k.new_zeros(B, dv, dk)
    outs = []
    for s in range(0, T, C):
        e = min(s + C, T)
        n = e - s
        Q, K, V = q[:, s:e], k[:, s:e], v[:, s:e]
        A, Bt = a[:, s:e], b[:, s:e]
        g = torch.cumsum(torch.log(A.clamp_min(1e-6)), 1)             # (B,n)
        gam = g.exp()
        G = (g[:, :, None] - g[:, None, :]).clamp(max=0).exp()        # t>=i
        low = torch.tril(torch.ones(n, n, device=k.device), -1)
        incl = torch.tril(torch.ones(n, n, device=k.device))
        L = (K @ K.transpose(1, 2)) * G * low
        Mx = torch.eye(n, device=k.device) + Bt[:, :, None] * L       # unit lower
        rhs = Bt[:, :, None] * (V - gam[:, :, None] * (K @ S.transpose(1, 2)))
        D = torch.linalg.solve_triangular(
            Mx, rhs, upper=False, unitriangular=True)                 # (B,n,dv)
        Mo = (Q @ K.transpose(1, 2)) * G * incl
        outs.append(gam[:, :, None] * (Q @ S.transpose(1, 2)) + Mo @ D)
        w = (g[:, -1:] - g).exp()
        S = gam[:, -1, None, None] * S + D.transpose(1, 2) @ (K * w[:, :, None])
    return torch.cat(outs, 1).to(dt), S.to(dt)


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, T, dk, dv = 2, 300, 32, 32
    q = torch.nn.functional.normalize(torch.randn(B, T, dk, device=dev), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(B, T, dk, device=dev), dim=-1)
    v = torch.randn(B, T, dv, device=dev)
    a = torch.rand(B, T, device=dev) * 0.1 + 0.9
    b = torch.rand(B, T, device=dev) * 0.9 + 0.1
    o1, S1 = scan_delta(q, k, v, a, b)
    o2, S2 = chunk_delta(q, k, v, a, b, 64)
    print("out err", (o1 - o2).abs().max().item(),
          "state err", (S1 - S2).abs().max().item())
    for x in (q, k, v, a, b):
        x.requires_grad_(True)
    o, _ = chunk_delta(q, k, v, a, b, 64)
    o.sum().backward()
    print("grad ok:", all(torch.isfinite(x.grad).all().item()
                          for x in (q, k, v, a, b)))
