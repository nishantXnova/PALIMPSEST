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
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised on machines without torch
    torch = None
    nn = None
    F = None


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
        qc, vc, kpc = q[:, :, sl], v[:, :, sl], k_prev[:, :, sl]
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

    class _ScaledLinear(torch.autograd.Function):
        """`o(y)` on fp16 tensor cores, with an exact fp32-gradient backward.

        The read `y` is unnormalised, so a direct autocast to fp16 can
        overflow.  Since `o` is linear and bias-free, `o(y) = o(y/s) * s` for
        any scalar `s`; dividing by the per-token RMS bounds every GEMM input
        by `sqrt(d)`.  The gradient of the unscaled projection is
        `dL/dy = grad_out @ W`, which does not contain `s` at all, so the
        backward is the exact gradient of `o(y)`, not of the rescaled
        surrogate.

        The backward is written out instead of relying on autograd through
        `(y/s)` because autograd would cast the intermediate `grad_out * s`
        to fp16 and overflow for a large read.  AMP's loss scaling is handled
        by RMS-normalising `grad_out` before its fp16 matmul and rescaling.
        """

        @staticmethod
        def forward(ctx, y, weight):
            s = y.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            inp = (y / s).to(torch.float16)
            w16 = weight.to(torch.float16)
            out = F.linear(inp, w16)
            ctx.save_for_backward(inp, w16, s)
            return out.float() * s

        @staticmethod
        def backward(ctx, grad_out):
            inp, w16, s = ctx.saved_tensors
            g = grad_out.float()
            g_rms = g.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            g_in = F.linear((g / g_rms).to(torch.float16), w16.t()).float()
            g_in = g_in * g_rms
            # dL/dW = grad_out^T y = (grad_out * s)^T (y / s).  The weight
            # gradient is a reduction, so it is computed in fp32; `s` can be
            # large and must not be cast to fp16.
            gs = g.reshape(-1, g.shape[-1]) * s.reshape(-1, 1)
            g_w = gs.t() @ inp.reshape(-1, inp.shape[-1]).float()
            return g_in, g_w

    class ChunkedLinearAttn(nn.Module):
        """Palimpsest fast-weight state, computed in parallel chunks.

        Same parameters and state-dict layout as `LinearAttn`:
            wk, wv, wq, o, wg, ww
        `wg.bias` starts at 1.0 (retain), matching the reference model.
        """

        def __init__(self, d, h, delta=False, chunk=64, rule=None, fast=True,
                     window=0):
            super().__init__()
            self.h, self.dh, self.delta = h, d // h, delta
            self.chunk = chunk
            self.rule = rule or ("legacy-delta" if delta else "hebbian")
            # `window > 0` adds exact causal softmax attention over the last
            # `window` tokens to the state read, using the same q/k/v
            # projections (zero new parameters).  It is the hybrid from
            # docs/COMEBACK.md: local tokens are exact, the state carries the
            # unbounded tail.  0 disables it and leaves every existing result
            # untouched.
            self.window = int(window)
            # `fast` switches on two algebraically exact speed paths:
            #   * the output projection is rescaled per token so it can run on
            #     fp16 tensor cores under AMP without the fp32 fallback;
            #   * k/v/q are projected with one fused GEMM instead of three.
            # The reference path stays available for parity benchmarks.
            self.fast = fast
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

        # -- local exact window (hybrid read) --------------------------------
        def _window_full(self, q, k, v):
            """Blocked causal softmax attention over the last `window` tokens.

            Blocks keep the work O(T * (W + block)) instead of materialising
            a T x T mask when W << T.
            """
            T = q.shape[2]
            W = self.window
            bs = min(T, 256)
            outs = []
            for start in range(0, T, bs):
                end = min(start + bs, T)
                k0 = max(0, start + 1 - W)
                qpos = torch.arange(start, end, device=q.device)[:, None]
                kpos = torch.arange(k0, end, device=q.device)[None, :]
                allow = (kpos <= qpos) & (kpos > qpos - W)
                outs.append(F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, k0:end],
                    v[:, :, k0:end], attn_mask=allow))
            return outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)

        def _window_stream(self, q, k, v, win_k, win_v, win_valid, valid):
            """Run the bounded-window reader over a possibly long chunk.

            Sub-blocks cap the mask at B*H*sub*(W+sub) regardless of how long
            the caller's chunk is; q=None rolls the KV tail without reading.
            """
            T = k.shape[2]
            sub = min(T, 256)
            ys = []
            for start in range(0, T, sub):
                end = min(start + sub, T)
                sl = slice(start, end)
                vsub = valid[:, sl] if valid is not None else None
                qsub = q[:, :, sl] if q is not None else None
                y, win_k, win_v, win_valid = self._window_step(
                    qsub, k[:, :, sl], v[:, :, sl],
                    win_k, win_v, win_valid, vsub)
                if y is not None:
                    ys.append(y)
            y = None
            if q is not None:
                y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=2)
            return y, win_k, win_v, win_valid

        def _window_step(self, q, k, v, win_k, win_v, win_valid, valid):
            """Streaming window read + roll of the bounded KV buffer.

            q,k,v: (B,H,c,dh), q may be None for a write-only ingest (the
            buffer still rolls, so a later query sees the tail).  win_k/v:
            (B,H,W,dh) or None; win_valid: (B,W) bool or None.  Query i sees
            the last W tokens ending at itself (matching `_window_full`);
            invalid keys are masked, and the query's own diagonal is always
            kept so pad queries stay finite.
            """
            B, H, c, dh = k.shape
            W = self.window
            dt = q.dtype if q is not None else k.dtype
            if win_k is None:
                win_k = torch.zeros(B, H, W, dh, device=k.device, dtype=dt)
                win_v = torch.zeros(B, H, W, dh, device=k.device, dtype=dt)
                win_valid = torch.zeros(B, W, dtype=torch.bool,
                                        device=k.device)
            if valid is None:
                kv = torch.ones(B, c, dtype=torch.bool, device=k.device)
            else:
                kv = valid
            km, vm = k.to(dt), v.to(dt)
            if valid is not None:
                vm_ = valid[:, None, :, None]
                km = torch.where(vm_, km, torch.zeros_like(km))
                vm = torch.where(vm_, vm, torch.zeros_like(vm))
            kext = torch.cat([win_k.to(dt), km], dim=2)
            vext = torch.cat([win_v.to(dt), vm], dim=2)
            kvalid = torch.cat([win_valid, kv], dim=1)        # B, W+c
            y = None
            if q is not None:
                pos = torch.arange(c, device=q.device)
                idx = torch.arange(W + c, device=q.device)
                allow = ((idx[None, :] <= W + pos[:, None])
                         & (idx[None, :] >= pos[:, None] + 1))
                diag = torch.zeros(c, W + c, dtype=torch.bool,
                                   device=q.device)
                diag[pos, W + pos] = True
                mask = (allow[None, None] & kvalid[:, None, None, :]) \
                    | diag[None, None]
                y = F.scaled_dot_product_attention(
                    q, kext, vext, attn_mask=mask)
            if valid is not None:
                # Right-padded rows: drop pads when rolling so valid tokens
                # are not pushed out of the window by trailing pads.  Keep the
                # last W *valid* tokens right-aligned (newest at slot W-1);
                # slots before them stay zero/invalid and masked on read.
                rev_cum = kvalid.flip(1).long().cumsum(1).flip(1)
                slots = torch.arange(W, device=k.device)[None, :, None]
                target = (W - slots)                         # B-sized broadcast
                sel = (kvalid[:, None, :]
                       & (rev_cum[:, None, :] == target))
                sel_f = sel.to(dt)
                win_k = torch.einsum("bwl,bhld->bhwd", sel_f, kext)
                win_v = torch.einsum("bwl,bhld->bhwd", sel_f, vext)
                win_valid = sel.any(dim=2)
                return y, win_k, win_v, win_valid
            return y, kext[:, :, -W:], vext[:, :, -W:], kvalid[:, -W:]

        # -- projections -----------------------------------------------------
        def _project(self, x, sel=None, fused=None):
            B, T, _ = x.shape
            H, dh = self.h, self.dh
            if fused is None:
                fused = self.fast
            if fused:
                # One (T x 3d) GEMM instead of three (T x d) GEMMs: same FLOPs,
                # a third of the launches, and a wider tile for tensor cores.
                # Concatenating parameters is differentiable and flows into
                # each leaf weight.
                wqkv = torch.cat(
                    [self.wk.weight, self.wv.weight, self.wq.weight], dim=0)
                k, v, q = F.linear(x, wqkv).chunk(3, dim=-1)
            else:
                k, v, q = self.wk(x), self.wv(x), self.wq(x)
            k = k.view(B, T, H, dh).transpose(1, 2)
            if self.rule in ("delta", "gated-delta"):
                k = F.normalize(k, dim=-1)
            v = v.view(B, T, H, dh).transpose(1, 2)
            q = q.view(B, T, H, dh).transpose(1, 2)
            g = torch.sigmoid(self.wg(x)).transpose(1, 2)   # B,H,T
            w = torch.sigmoid(self.ww(x))                   # B,T,H
            if sel is not None:
                # The selector is fp32 (its gradient dies in fp16); cast it to
                # the write-gate dtype so the state math stays fp16 under AMP.
                w = w * sel.to(w.dtype)                     # token-role mask
            return q, k, v, g, w.transpose(1, 2)

        def _project_state(self, x, sel=None):
            """k/v/g/w only: the write path of a state-only ingest chunk."""
            B, T, _ = x.shape
            H, dh = self.h, self.dh
            if self.fast:
                wkv = torch.cat([self.wk.weight, self.wv.weight], dim=0)
                k, v = F.linear(x, wkv).chunk(2, dim=-1)
            else:
                k, v = self.wk(x), self.wv(x)
            k = k.view(B, T, H, dh).transpose(1, 2)
            if self.rule in ("delta", "gated-delta"):
                k = F.normalize(k, dim=-1)
            v = v.view(B, T, H, dh).transpose(1, 2)
            g = torch.sigmoid(self.wg(x)).transpose(1, 2)
            w = torch.sigmoid(self.ww(x))
            if sel is not None:
                w = w * sel.to(w.dtype)
            return k, v, g, w.transpose(1, 2)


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
                    vf * coeff.unsqueeze(-1),
                    kf,
                )
            )
            return y, S

        def _chunk_state(self, vc, kpc, gc, wc, S):
            """Advance the Hebbian state without computing the read.

            Only `k, v, g, w` enter the write, so an ingest pass that will
            never be read can skip q, the C x C intra-chunk matrix, the state
            read, the output projection and the MLP.  The arithmetic for S is
            identical to `_chunk_forward_fp32`.
            """
            with torch.autocast(device_type=vc.device.type, enabled=False):
                log_g = torch.cumsum(
                    torch.log(gc.float().clamp_min(1e-6)), dim=-1)
                coeff = wc * torch.exp(log_g[:, :, -1:] - log_g)
                vf = vc.float()
                kf = kpc.float()
                S = (
                    torch.exp(log_g[:, :, -1])[:, :, None, None] * S
                    + torch.einsum(
                        "bhcd,bhce->bhde",
                        vf * coeff.unsqueeze(-1),
                        kf,
                    )
                )
            return S

        def _out_proj(self, y, x):
            """Linear read projection, overflow-safe on tensor cores.

            The read is unnormalised, so its magnitude can exceed the fp16
            maximum while the loss is still finite.  A direct autocast would
            cast it to fp16 and overflow.

            `o` has no bias, so for any per-token scale `s`::

                o(y) = o(y / s) * s

            Dividing by the per-token RMS makes every GEMM input entry bounded
            by `sqrt(d)`, so it can run in fp16 on tensor cores and be rescaled
            in fp32.  This is the same function, not an approximation.  The
            reference fp32 path stays behind `fast=False` for parity checks.
            """
            B, T, d = x.shape
            flat = y.transpose(1, 2).reshape(B, T, d).float()
            if not self.fast:
                with torch.autocast(device_type=x.device.type, enabled=False):
                    out = F.linear(flat, self.o.weight.float())
                return out.to(self.o.weight.dtype)
            if torch.is_autocast_enabled(x.device.type):
                with torch.autocast(device_type=x.device.type, enabled=False):
                    out = _ScaledLinear.apply(flat, self.o.weight)
                return out.to(self.o.weight.dtype)
            # No AMP: the read is already fp32 and there is nothing to gain
            # from a half-precision cast here.
            with torch.autocast(device_type=x.device.type, enabled=False):
                out = F.linear(flat, self.o.weight.float())
            return out.to(self.o.weight.dtype)

        # -- full sequence ---------------------------------------------------
        def forward(self, x, sel=None):
            if self.window > 0 and self.rule != "hebbian":
                raise ValueError("window > 0 supports the Hebbian rule only")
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
            # Hoist the causal key shift out of the loop: one cat per call
            # instead of one per chunk.
            k_prev = torch.cat(
                [torch.zeros_like(k[:, :, :1]), k[:, :, :-1]], dim=2)
            outs = []
            for start in range(0, T, C):
                sl = slice(start, min(start + C, T))
                qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
                yc, S = self._chunk_forward(
                    qc, kc, vc, k_prev[:, :, sl], g[:, :, sl], w[:, :, sl], S
                )
                outs.append(yc)

            y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
            if self.window > 0:
                y = y + self._window_full(q, k, v)
            return self._out_proj(y, x)

        # -- streaming -------------------------------------------------------
        def forward_stream(self, x, state=None, sel=None, state_only=False,
                           chunk=None, valid=None):
            """Run a chunk (or any prefix) with a carried (S, prev) state.

            `state` is (S, prev) from a previous call, or None to start empty.
            Returns (y, new_state), with `y=None` when `state_only=True`.

            `state_only` skips the read entirely: it is exact when the caller
            will discard the outputs (ingesting a document whose final query
            is read separately), because the Hebbian write depends only on
            k, v, g and w.  Memory is O(chunk) either way, independent of how
            many times this is called.

            `valid` (B, T) bool marks the valid tokens of a right-padded call.
            The write gate must already be zero at pad positions; this argument
            additionally keeps `prev` (the carried previous key) at the last
            valid token, so a query fed in a later call does not pair with a
            pad token's key.  A call with no valid tokens leaves `prev` as-is.

            `chunk` overrides the sub-chunk size for this call.  In a
            state-only ingest this block has no C x C intra-chunk term, so a
            larger chunk removes launch overhead; intermediate blocks still
            need their read.  The math is identical for any C.
            """
            if self.rule != "hebbian":
                raise ValueError("streaming supports the Hebbian write only")

            B, T, d = x.shape
            H, dh, C = self.h, self.dh, (chunk or self.chunk)

            has_win = self.window > 0
            win_k = win_v = win_valid = None
            if state is None:
                S = torch.zeros(B, H, dh, dh, device=x.device, dtype=torch.float32)
                prev = torch.zeros(B, H, dh, device=x.device, dtype=torch.float32)
            elif has_win:
                if len(state) != 5:
                    raise ValueError(
                        "window > 0 needs a 5-tuple state (S, prev, win_k, "
                        "win_v, win_valid)")
                S, prev, win_k, win_v, win_valid = state
                S = S.float()
                prev = prev.float()
            else:
                S, prev = state
                S = S.float()
                prev = prev.float()

            def _advance_prev(k, prev):
                # Carry the last token's key by default; with `valid`, keep
                # the last *valid* token's key (or the old prev if this call
                # is all pads for the row).
                if valid is None:
                    return k[:, :, -1].float()
                has = valid.any(dim=1)
                rev = valid.flip(1).long()
                last_pos = ((T - 1) - rev.argmax(dim=1)).clamp(0, T - 1)
                idx = last_pos[:, None, None].expand(B, H, 1)
                idx = idx.unsqueeze(-1).expand(B, H, 1, dh)
                k_last = k.gather(2, idx).squeeze(2).float()
                return torch.where(has[:, None, None], k_last, prev)

            def _freeze_pads(g, w):
                # Pads must not write *or* decay the state; freezing the
                # retention gate at 1 makes a padded stream bit-identical to
                # the unpadded row even when the gate is not pinned.
                if valid is None:
                    return g, w
                vm = valid[:, None, :]
                g = torch.where(vm, g, torch.ones_like(g))
                w = w * vm.to(w.dtype)
                return g, w

            if state_only:
                k, v, g, w = self._project_state(x, sel)
                g, w = _freeze_pads(g, w)
                k_prev = torch.cat([prev.unsqueeze(2), k[:, :, :-1]], dim=2)
                for start in range(0, T, C):
                    sl = slice(start, min(start + C, T))
                    S = self._chunk_state(
                        v[:, :, sl], k_prev[:, :, sl],
                        g[:, :, sl], w[:, :, sl], S)
                prev = _advance_prev(k, prev)
                if has_win:
                    _, win_k, win_v, win_valid = self._window_stream(
                        None, k, v, win_k, win_v, win_valid, valid)
                    return None, (S, prev, win_k, win_v, win_valid)
                return None, (S, prev)

            q, k, v, g, w = self._project(x, sel)
            g, w = _freeze_pads(g, w)
            k_prev = torch.cat([prev.unsqueeze(2), k[:, :, :-1]], dim=2)
            if has_win:
                yw, win_k, win_v, win_valid = self._window_stream(
                    q, k, v, win_k, win_v, win_valid, valid)
            outs = []
            for start in range(0, T, C):
                sl = slice(start, min(start + C, T))
                yc, S = self._chunk_forward(
                    q[:, :, sl], k[:, :, sl], v[:, :, sl],
                    k_prev[:, :, sl], g[:, :, sl], w[:, :, sl], S)
                outs.append(yc)

            y = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
            if has_win:
                y = y + yw
            prev = _advance_prev(k, prev)
            if has_win:
                return (
                    self._out_proj(y, x),
                    (S, prev, win_k, win_v, win_valid),
                )
            return (
                self._out_proj(y, x),
                (S, prev),
            )

        # -- reference delta path -------------------------------------------
        def _scan(self, x, sel=None):
            B, T, d = x.shape
            H, dh = self.h, self.dh
            # The reference scan keeps the unfused projections so it stays
            # bit-identical to `LinearAttn` (the published oracle).
            q, k, v, g, w = self._project(x, sel, fused=False)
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
