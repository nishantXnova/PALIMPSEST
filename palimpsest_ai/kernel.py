"""Exact chunked fast-weight kernel used by Palimpsest.

The reference update is a per-token recurrence:

    S_t = g_t * S_{t-1} + w_t * (v_t outer k_{t-1})
    y_t = S_t q_t

This module computes the same result in chunks of C tokens, so only the
inter-chunk state is sequential (T/C steps instead of T).  It is exact against
the scan to ~1e-7 (see `tests/test_api.py`) and is the fast path on both CPU
and CUDA.

The delta / gated-delta variants use the WY solve in `chunk_delta`.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn
import torch.nn.functional as F


def _no_autocast(device: torch.device):
    """Disable autocast where the platform supports it.

    The chunk algebra is fp32 on purpose: a trained model's q·k can exceed the
    fp16 max on *future* pairs, which are multiplied by a causal ratio of
    exactly 0, and inf * 0 = NaN.  `.float()` alone is not enough under AMP,
    because autocast re-casts matmul inputs at dispatch.
    """
    try:
        return torch.autocast(device_type=device.type, enabled=False)
    except (RuntimeError, TypeError):  # pragma: no cover - old MPS builds
        return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# Delta rule (WY representation)
# ---------------------------------------------------------------------------
def scan_delta(q, k, v, a, b):
    """Per-token reference scan, the oracle for `chunk_delta`."""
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


def chunk_delta(q, k, v, a, b, C: int = 64, S0=None):
    """Exact chunked delta rule.  T need not divide C.

    `S0` optionally carries a state from a previous call, which is what makes
    the delta rule streamable chunk by chunk.
    """
    with _no_autocast(q.device):
        return _chunk_delta_fp32(q, k, v, a, b, C, S0)


def _chunk_delta_fp32(q, k, v, a, b, C: int = 64, S0=None):
    dt = q.dtype
    q, k, v, a, b = [x.float() for x in (q, k, v, a, b)]
    B, T, dk = k.shape
    dv = v.shape[-1]
    S = k.new_zeros(B, dv, dk) if S0 is None else S0.float()
    outs = []
    for s in range(0, T, C):
        e = min(s + C, T)
        n = e - s
        Q, K, V = q[:, s:e], k[:, s:e], v[:, s:e]
        A, Bt = a[:, s:e], b[:, s:e]
        g = torch.cumsum(torch.log(A.clamp_min(1e-6)), 1)
        gam = g.exp()
        G = (g[:, :, None] - g[:, None, :]).clamp(max=0).exp()
        low = torch.tril(torch.ones(n, n, device=k.device), -1)
        incl = torch.tril(torch.ones(n, n, device=k.device))
        L = (K @ K.transpose(1, 2)) * G * low
        M = torch.eye(n, device=k.device) + Bt[:, :, None] * L
        rhs = Bt[:, :, None] * (V - gam[:, :, None] * (K @ S.transpose(1, 2)))
        D = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
        Mo = (Q @ K.transpose(1, 2)) * G * incl
        outs.append(gam[:, :, None] * (Q @ S.transpose(1, 2)) + Mo @ D)
        w = (g[:, -1:] - g).exp()
        S = gam[:, -1, None, None] * S + D.transpose(1, 2) @ (K * w[:, :, None])
    return torch.cat(outs, 1).to(dt), S.to(dt)


# ---------------------------------------------------------------------------
# Palimpsest attention
# ---------------------------------------------------------------------------
class PalimpsestAttention(nn.Module):
    """Gated fast-weight attention with an exact chunked kernel.

    Parameters are named like a transformers attention module
    (`q_proj`, `k_proj`, `v_proj`, `o_proj`) plus the two gates
    (`g_proj` retention, `w_proj` write).
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        rule: str = "hebbian",
        chunk_size: int = 64,
        retention_gate_bias: float | None = None,
        write_gate_bias: float | None = None,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.rule = rule
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.g_proj = nn.Linear(d_model, n_head)  # retention gate
        self.w_proj = nn.Linear(d_model, n_head)  # write gate
        g_bias = 1.0 if retention_gate_bias is None else float(retention_gate_bias)
        nn.init.constant_(self.g_proj.bias, g_bias)
        if write_gate_bias is not None:
            nn.init.constant_(self.w_proj.bias, float(write_gate_bias))

        # Causal masks are constant per (size, device); rebuild them per chunk
        # is pure allocation overhead.  Never part of the state dict.
        self._mask_cache: dict[tuple[int, str], tuple] = {}

    def _masks(self, c: int, device: torch.device):
        key = (c, str(device))
        masks = self._mask_cache.get(key)
        if masks is None:
            causal = torch.tril(torch.ones(c, c, device=device, dtype=torch.bool))
            masks = (causal, ~causal)
            self._mask_cache[key] = masks
        return masks

    def _project(self, x, sel=None):
        B, T, _ = x.shape
        H, dh = self.n_head, self.head_dim
        k = self.k_proj(x).view(B, T, H, dh).transpose(1, 2)
        if self.rule in ("delta", "gated-delta"):
            k = F.normalize(k, dim=-1)
        v = self.v_proj(x).view(B, T, H, dh).transpose(1, 2)
        q = self.q_proj(x).view(B, T, H, dh).transpose(1, 2)
        g = torch.sigmoid(self.g_proj(x)).transpose(1, 2)  # B,H,T
        w = torch.sigmoid(self.w_proj(x))  # B,T,H
        if sel is not None:
            w = w * sel
        return q, k, v, g, w.transpose(1, 2)

    def _chunk_forward(self, qc, kc, vc, kpc, gc, wc, S):
        with _no_autocast(qc.device):
            return self._chunk_forward_fp32(qc, kc, vc, kpc, gc, wc, S)

    def _chunk_forward_fp32(self, qc, kc, vc, kpc, gc, wc, S):
        c = qc.shape[2]
        log_g = torch.cumsum(torch.log(gc.float().clamp_min(1e-6)), dim=-1)
        diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)
        _, noncausal = self._masks(c, qc.device)
        diff.masked_fill_(noncausal, -1e9)
        ratio = torch.exp(diff)

        qf, kf, vf = qc.float(), kpc.float(), vc.float()
        scores = torch.einsum("bhcd,bhjd->bhcj", qf, kf)
        scores = scores * ratio * wc.float().unsqueeze(-2)
        y_intra = torch.einsum("bhcj,bhjd->bhcd", scores, vf)

        y_inter = torch.einsum("bhij,bhcj->bhci", S, qf) * torch.exp(log_g).unsqueeze(-1)
        y = y_intra + y_inter

        coeff = wc * torch.exp(log_g[:, :, -1:] - log_g)
        S = torch.exp(log_g[:, :, -1])[:, :, None, None] * S + torch.einsum(
            "bhcd,bhce->bhde", vf * coeff.unsqueeze(-1), kf
        )
        return y, S

    def _out_proj(self, y, x):
        B, T, d = x.shape
        y = y.transpose(1, 2).reshape(B, T, d)
        weight = self.o_proj.weight
        # Keep the read projection in fp32.  The read is not normalised before
        # this projection (the following LayerNorm removes any scale), so its
        # magnitude can exceed the fp16 maximum while the loss is still fine.
        # Under autocast the projection would cast it to fp16 first and overflow.
        # Then return the parameter dtype so `model.half()` / `.bfloat16()`
        # keeps the residual stream in one dtype.
        with _no_autocast(x.device):
            out = F.linear(y.float(), weight.float())
        return out.to(weight.dtype)

    def forward(self, x, sel=None):
        if self.rule == "legacy-delta":
            return self._scan(x, sel)

        B, T, d = x.shape
        H, dh, C = self.n_head, self.head_dim, self.chunk_size
        q, k, v, g, w = self._project(x, sel)

        if self.rule in ("delta", "gated-delta"):
            qf = q.reshape(B * H, T, dh)
            k_prev = torch.cat([torch.zeros_like(k[:, :, :1]), k[:, :, :-1]], dim=2)
            kf = k_prev.reshape(B * H, T, dh)
            vf = v.reshape(B * H, T, dh)
            af = g if self.rule == "gated-delta" else torch.ones_like(g)
            af = af.reshape(B * H, T)
            bf = w.reshape(B * H, T)
            y, _ = chunk_delta(qf, kf, vf, af, bf, C)
            return self._out_proj(y.reshape(B, H, T, dh), x)

        S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
        prev = torch.zeros(B, H, dh, device=x.device, dtype=torch.float32)
        outs = []
        for start in range(0, T, C):
            sl = slice(start, min(start + C, T))
            qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            kpc = torch.cat([prev.unsqueeze(2), kc[:, :, :-1]], dim=2)
            yc, S = self._chunk_forward(qc, kc, vc, kpc, g[:, :, sl], w[:, :, sl], S)
            outs.append(yc)
            prev = kc[:, :, -1].float()

        y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
        return self._out_proj(y, x)

    def forward_stream(self, x, state=None, sel=None):
        """Run a chunk with a carried `(S, prev)` state.

        Memory is O(head_dim^2) per layer and independent of how many tokens
        have been streamed.  This is the unbounded-context path.  It supports
        the Hebbian, delta, and gated-delta writes; `legacy-delta` is a
        research-only per-token scan and uses `forward()`.
        """
        if self.rule == "legacy-delta":
            raise ValueError(
                "streaming supports hebbian, delta and gated-delta; "
                f"use forward() for rule={self.rule!r}"
            )

        B, T, _ = x.shape
        H, dh, C = self.n_head, self.head_dim, self.chunk_size

        if state is None:
            S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
            prev = torch.zeros(B, H, dh, device=x.device, dtype=torch.float32)
        else:
            S, prev = state
            S, prev = S.float(), prev.float()

        if T == 0:
            return self._out_proj(torch.zeros(B, H, 0, dh, device=x.device, dtype=x.dtype), x), (
                S,
                prev,
            )

        q, k, v, g, w = self._project(x, sel)

        if self.rule in ("delta", "gated-delta"):
            # Same shift as `forward`: token t writes with key t-1.  The first
            # key of this call is the last key carried from the previous one,
            # which is exactly what makes the split exact.
            k_prev = torch.cat([prev.unsqueeze(2), k[:, :, :-1]], dim=2)
            af = g if self.rule == "gated-delta" else torch.ones_like(g)
            y, S = chunk_delta(
                q.reshape(B * H, T, dh),
                k_prev.reshape(B * H, T, dh),
                v.reshape(B * H, T, dh),
                af.reshape(B * H, T),
                w.reshape(B * H, T),
                C,
                S.reshape(B * H, dh, dh),
            )
            # The kernel mirrors the query dtype; the carried state is fp32.
            S = S.float().reshape(B, H, dh, dh)
            prev = k[:, :, -1].float()
            return self._out_proj(y.reshape(B, H, T, dh), x), (S, prev)

        outs = []
        for start in range(0, T, C):
            sl = slice(start, min(start + C, T))
            qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            kpc = torch.cat([prev.unsqueeze(2), kc[:, :, :-1]], dim=2)
            yc, S = self._chunk_forward(qc, kc, vc, kpc, g[:, :, sl], w[:, :, sl], S)
            outs.append(yc)
            prev = kc[:, :, -1].float()

        y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
        return self._out_proj(y, x), (S, prev)

    def _scan(self, x, sel=None):
        B, T, d = x.shape
        H, dh = self.n_head, self.head_dim
        q, k, v, g, w = self._project(x, sel)
        S = torch.zeros(B, H, dh, dh, device=x.device, dtype=x.dtype)
        prev = torch.zeros(B, H, dh, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            vt = v[:, :, t]
            err = vt - torch.einsum("bhij,bhj->bhi", S, prev)
            write = err.unsqueeze(-1) * prev.unsqueeze(-2)
            S = g[:, :, t, None, None] * S + w[:, :, t, None, None] * write
            outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, :, t]))
            prev = k[:, :, t]
        r = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, d)
        return self.o_proj(r)
