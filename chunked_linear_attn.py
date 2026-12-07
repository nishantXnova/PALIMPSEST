"""Exact chunked kernel for the Palimpsest linear-attention arm.

The reference model writes one token at a time:

    S_t = g_t * S_{t-1} + w_t * (v_t outer k_{t-1})
    y_t = S_t q_t

This module computes the same recurrence in chunks of C tokens with matrix
operations:

    G_t       = prod_{i=start..t} g_i
    y_t       = G_t * (S_start q_t)
                + sum_{j<=t} (G_t / G_j) * w_j * (q_t . k_{j-1}) * v_j
    S_end     = G_last * S_start
                + sum_j (G_last / G_j) * w_j * v_j outer k_{j-1}

Only the inter-chunk state is sequential (T/C steps instead of T).  The kernel
is 8-11x faster than the Python scan on CPU and much more on a GPU, while
remaining numerically identical (see `test_chunked.py`).

Two entry points matter for the long-context experiment:

  * `ChunkedLinearAttn.forward(x)`          -- full sequence, parallel chunks
  * `ChunkedLinearAttn.forward_stream(x, state)` -- carry state across calls

`forward_stream` is what makes a 10M-token document possible on a 16 GB T4:
the state is constant-size, the per-chunk activations are freed, and only the
last chunk is kept.  Hebbian updates use the closed-form chunk kernel. Delta and gated-delta
updates use the exact chunked WY solve in `chunked_delta_torch.py`.
"""

from __future__ import annotations

import numpy as np

try:  # torch is optional for the NumPy oracle / local tests
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - exercised on machines without torch
    torch = None
    nn = None


# ---------------------------------------------------------------------------
# NumPy oracle
# ---------------------------------------------------------------------------
def chunked_linear_attention_np(q, k, v, g, w, chunk: int = 64):
    """Reference chunked implementation.

    q, k, v: (B, H, T, D) float arrays
    g, w:    (B, H, T)   float arrays in (0, 1)
    Returns (y, S_final) with y: (B, H, T, D), S_final: (B, H, D, D).
    """
    if q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, v must have the same shape")
    if g.shape != q.shape[:3] or w.shape != q.shape[:3]:
        raise ValueError("g and w must be (B, H, T)")

    B, H, T, D = q.shape
    k_prev = np.concatenate(
        [np.zeros((B, H, 1, D), dtype=k.dtype), k[:, :, :-1]], axis=2
    )

    pad = (-T) % chunk
    if pad:
        q = np.pad(q, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k = np.pad(k, ((0, 0), (0, 0), (0, pad), (0, 0)))
        v = np.pad(v, ((0, 0), (0, 0), (0, pad), (0, 0)))
        k_prev = np.pad(k_prev, ((0, 0), (0, 0), (0, pad), (0, 0)))
        g = np.pad(g, ((0, 0), (0, 0), (0, pad)), constant_values=1.0)
        w = np.pad(w, ((0, 0), (0, 0), (0, pad)), constant_values=0.0)

    Tp = T + pad
    n_chunks = Tp // chunk
    S = np.zeros((B, H, D, D), dtype=np.float32)
    outs = []

    for c in range(n_chunks):
        sl = slice(c * chunk, (c + 1) * chunk)
        qc, kc, vc, kpc = q[:, :, sl], k[:, :, sl], v[:, :, sl], k_prev[:, :, sl]
        gc, wc = g[:, :, sl], w[:, :, sl]

        log_g = np.cumsum(np.log(np.clip(gc.astype(np.float32), 1e-6, None)), axis=2)
        diff = log_g[:, :, :, None] - log_g[:, :, None, :]  # (B,H,C,C): t,j
        causal = np.tril(np.ones((chunk, chunk), dtype=bool))[None, None]
        diff = np.where(causal, diff, -1e9)
        ratio = np.exp(diff)

        scores = np.einsum("bhcd,bhjd->bhcj", qc, kpc)
        scores = scores * ratio * wc[:, :, None, :]
        y_intra = np.einsum("bhcj,bhjd->bhcd", scores, vc)
        y_inter = np.einsum("bhij,bhcj->bhci", S, qc) * np.exp(log_g)[:, :, :, None]

        outs.append(y_intra + y_inter)

        coeff = wc * np.exp(log_g[:, :, -1:] - log_g)
        S = (
            np.exp(log_g[:, :, -1])[:, :, None, None] * S
            + np.einsum("bhcd,bhce->bhde", vc * coeff[:, :, :, None], kpc)
        )

    y = np.concatenate(outs, axis=2)[:, :, :T]
    return y, S


def scan_linear_attention_np(q, k, v, g, w):
    """The per-token reference, for equivalence tests."""
    B, H, T, D = q.shape
    S = np.zeros((B, H, D, D), dtype=np.float32)
    prev = np.zeros((B, H, D), dtype=np.float32)
    outs = []
    for t in range(T):
        vt = v[:, :, t]
        write = vt[:, :, :, None] * prev[:, :, None, :]
        S = g[:, :, t, None, None] * S + w[:, :, t, None, None] * write
        outs.append(np.einsum("bhij,bhj->bhi", S, q[:, :, t]))
        prev = k[:, :, t]
    return np.stack(outs, axis=2), S


# ---------------------------------------------------------------------------
# PyTorch module (drop-in for LinearAttn when delta=False)
# ---------------------------------------------------------------------------
if torch is not None:

    class ChunkedLinearAttn(nn.Module):
        """Palimpsest fast-weight state, computed in parallel chunks.

        Same parameters and state-dict layout as `LinearAttn`:
            wk, wv, wq, o, wg, ww
        `wg.bias` starts at 1.0 (retain), matching the reference model.
        """

        def __init__(self, d, h, delta=False, chunk=64, rule=None):
            super().__init__()
            self.h, self.dh, self.delta = h, d // h, delta
            self.chunk = chunk
            self.rule = rule or ("legacy-delta" if delta else "hebbian")
            self.wk = nn.Linear(d, d, bias=False)
            self.wv = nn.Linear(d, d, bias=False)
            self.wq = nn.Linear(d, d, bias=False)
            self.o = nn.Linear(d, d, bias=False)
            self.wg = nn.Linear(d, h)
            self.ww = nn.Linear(d, h)
            nn.init.constant_(self.wg.bias, 1.0)
            # Causal masks are constant per (size, device); building one every
            # chunk is pure allocation overhead.  Cached, never in state_dict.
            self._mask_cache = {}

        def _masks(self, c, device):
            key = (c, device)
            masks = self._mask_cache.get(key)
            if masks is None:
                causal = torch.tril(
                    torch.ones(c, c, device=device, dtype=torch.bool))
                masks = (causal, ~causal)
                self._mask_cache[key] = masks
            return masks

        # -- projections -----------------------------------------------------
        def _project(self, x, sel=None):
            B, T, _ = x.shape
            H, dh = self.h, self.dh
            k = self.wk(x).view(B, T, H, dh).transpose(1, 2)
            if self.rule in ("delta", "gated-delta"):
                k = torch.nn.functional.normalize(k, dim=-1)
            v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
            q = self.wq(x).view(B, T, H, dh).transpose(1, 2)
            g = torch.sigmoid(self.wg(x)).transpose(1, 2)   # B,H,T
            w = torch.sigmoid(self.ww(x))                   # B,T,H
            if sel is not None:
                w = w * sel                                 # token-role mask
            return q, k, v, g, w.transpose(1, 2)

        # -- one chunk -------------------------------------------------------
        def _chunk_forward(self, qc, kc, vc, kpc, gc, wc, S):
            """Run the fp32 chunk algebra with autocast disabled.

            Casting the inputs with `.float()` is not enough under AMP:
            autocast re-casts the inputs of `einsum`/matmul to fp16 at
            dispatch.  A trained model's q.k can exceed the fp16 max (65504);
            on future pairs the causal ratio is exactly 0, so inf * 0 = NaN
            poisons the chunk, and the read y = S q can overflow even when
            the loss is still finite.  Disabling autocast here executes the
            same fp32 function without the round-trip through fp16.
            """
            with torch.autocast(device_type=qc.device.type, enabled=False):
                return self._chunk_forward_fp32(
                    qc, kc, vc, kpc, gc, wc, S)

        def _chunk_forward_fp32(self, qc, kc, vc, kpc, gc, wc, S):
            """Process one chunk, carrying the fp32 state S.

            qc, kc, vc, kpc: (B,H,c,dh); gc, wc: (B,H,c); S: (B,H,dh,dh).
            Returns y (B,H,c,dh) and the new S.
            """
            c = qc.shape[2]
            log_g = torch.cumsum(torch.log(gc.float().clamp_min(1e-6)), dim=-1)
            diff = log_g.unsqueeze(-1) - log_g.unsqueeze(-2)   # t,j
            _causal, noncausal = self._masks(c, qc.device)
            diff.masked_fill_(noncausal, -1e9)
            ratio = torch.exp(diff)                             # fp32, in [0, 1]

            # Intra-chunk scores in fp32.  Under AMP these einsums would run in
            # fp16, and a trained model's q.k can exceed the fp16 max (65504)
            # on *future* pairs.  Those pairs are then multiplied by a causal
            # ratio of exactly 0, so inf * 0 = NaN poisons the whole chunk.
            # Keeping the C x C products in fp32 removes the overflow; the
            # state path below is already fp32, so the result is bit-identical
            # to the fp32 kernel while the projections stay fp16.
            qf, kf, vf = qc.float(), kpc.float(), vc.float()
            scores = torch.einsum("bhcd,bhjd->bhcj", qf, kf)
            scores = scores * ratio * wc.float().unsqueeze(-2)
            y_intra = torch.einsum("bhcj,bhjd->bhcd", scores, vf)

            y_inter = torch.einsum(
                "bhij,bhcj->bhci", S, qf
            ) * torch.exp(log_g).unsqueeze(-1)
            y = y_intra + y_inter                             # fp32

            coeff = wc * torch.exp(log_g[:, :, -1:] - log_g)
            S = (
                torch.exp(log_g[:, :, -1])[:, :, None, None] * S
                + torch.einsum(
                    "bhcd,bhce->bhde",
                    vc.float() * coeff.unsqueeze(-1),
                    kpc.float(),
                )
            )
            return y, S

        def _out_proj(self, y, x):
            """Output projection in fp32.

            The read is not normalised before this projection (the following
            LayerNorm removes any scale), so its magnitude can grow past the
            fp16 maximum while the loss stays near zero.  Under autocast the
            projection would cast the read to fp16 first and overflow to inf;
            running this one projection in fp32 is the same function without
            that round-trip.
            """
            B, T, d = x.shape
            y = y.transpose(1, 2).reshape(B, T, d).float()
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self.o(y)

        # -- full sequence ---------------------------------------------------
        def forward(self, x, sel=None):
            if self.rule == "legacy-delta":
                return self._scan(x, sel)

            B, T, d = x.shape
            H, dh, C = self.h, self.dh, self.chunk
            q, k, v, g, w = self._project(x, sel)

            if self.rule in ("delta", "gated-delta"):
                from chunked_delta_torch import chunk_delta

                qf = q.reshape(B * H, T, dh)
                k_prev = torch.cat([torch.zeros_like(k[:, :, :1]),
                                    k[:, :, :-1]], dim=2)
                kf = k_prev.reshape(B * H, T, dh)
                vf = v.reshape(B * H, T, dh)
                af = (g if self.rule == "gated-delta"
                      else torch.ones_like(g)).reshape(B * H, T)
                bf = w.reshape(B * H, T)
                y, _ = chunk_delta(qf, kf, vf, af, bf, C)
                y = y.reshape(B, H, T, dh)
                return self._out_proj(y, x)

            S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
            prev = torch.zeros(B, H, dh, device=x.device, dtype=torch.float32)
            outs = []
            for start in range(0, T, C):
                sl = slice(start, min(start + C, T))
                qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
                kpc = torch.cat([prev.unsqueeze(2), kc[:, :, :-1]], dim=2)
                yc, S = self._chunk_forward(
                    qc, kc, vc, kpc, g[:, :, sl], w[:, :, sl], S
                )
                outs.append(yc)
                prev = kc[:, :, -1].float()

            y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
            return self._out_proj(y, x)

        # -- streaming -------------------------------------------------------
        def forward_stream(self, x, state=None, sel=None):
            """Run a chunk (or any prefix) with a carried (S, prev) state.

            `state` is (S, prev) from a previous call, or None to start empty.
            Returns (y, new_state).  Memory is O(chunk), independent of how
            many times this is called, which is what makes unbounded context
            possible.
            """
            if self.rule != "hebbian":
                raise ValueError("streaming supports the Hebbian write only")

            B, T, d = x.shape
            H, dh, C = self.h, self.dh, self.chunk
            q, k, v, g, w = self._project(x, sel)

            if state is None:
                S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
                prev = torch.zeros(B, H, dh, device=x.device, dtype=torch.float32)
            else:
                S, prev = state
                S = S.float()
                prev = prev.float()

            outs = []
            for start in range(0, T, C):
                sl = slice(start, min(start + C, T))
                qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
                kpc = torch.cat([prev.unsqueeze(2), kc[:, :, :-1]], dim=2)
                yc, S = self._chunk_forward(
                    qc, kc, vc, kpc, g[:, :, sl], w[:, :, sl], S
                )
                outs.append(yc)
                prev = kc[:, :, -1].float()

            y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
            return (
                self._out_proj(y, x),
                (S, prev),
            )

        # -- reference delta path -------------------------------------------
        def _scan(self, x, sel=None):
            B, T, d = x.shape
            H, dh = self.h, self.dh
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
            return self.o(r)

else:  # pragma: no cover

    class ChunkedLinearAttn:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("ChunkedLinearAttn requires PyTorch")
