"""T4 head-to-head: dense softmax attention vs Palimpsest linear attention.

Both models are the SAME transformer except for the attention layer, which has
the same parameter count (4*d^2).  So any difference is the substrate, not size.

  softmax    : causal softmax attention, learned positions
  rope       : causal softmax attention with rotary positions
  hebbian    : gated linear attention with a Hebbian fast-weight write
  delta      : fast-weight delta-rule update
  gated-delta: delta-rule update with learned per-token decay

Task: byte-level language modelling on TinyStories (falls back to a local file
or synthetic text).  Train at short context, evaluate at longer context.

The linear arm now uses the exact chunked kernel (`chunked_linear_attn.py`),
verified against the per-token scan in `test_chunked.py` (errors ~1e-7,
gradients ~1e-7) and 8-11x faster on CPU.  `--scan` keeps the old reference
path for debugging; the delta-rule variant still uses the scan.

Usage:
  python t4_experiment.py --smoke
  python t4_experiment.py --fp16 --steps 2000 --T 256 --seeds 0,1,2
  python t4_experiment.py --fp16 --steps 5000 --T 512 --max-T 2048 --no-pos
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from chunked_linear_attn import ChunkedLinearAttn

# torch >= 2.0 moved AMP under torch.amp; keep a fallback for older builds.
_NEW_AMP = hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")


def make_scaler(enabled):
    if _NEW_AMP:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(enabled):
    if _NEW_AMP:
        return torch.autocast(device_type="cuda", enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def peak_mb(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return 0.0


def apply_rope(q, k, base=10000.0):
    """Rotary position embedding. q, k: (B,H,T,Dh) with Dh even."""
    T, Dh = q.shape[-2:]
    inv = 1.0 / (base ** (torch.arange(0, Dh, 2, device=q.device).float() / Dh))
    ang = torch.outer(torch.arange(T, device=q.device).float(), inv)
    cos = torch.repeat_interleave(ang.cos(), 2, dim=-1)[None, None]
    sin = torch.repeat_interleave(ang.sin(), 2, dim=-1)[None, None]
    cos, sin = cos.to(q.dtype), sin.to(q.dtype)

    def rotate_half(x):
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


# ---------------------------------------------------------------------------
# attention layers (equal parameter count: 4*d^2, within ~0.2%)
# ---------------------------------------------------------------------------
class SoftmaxAttn(nn.Module):
    def __init__(self, d, h, rope=False):
        super().__init__()
        self.h, self.dh, self.rope = h, d // h, rope
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        if self.rope:
            q, k = apply_rope(q, k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, d))


class LinearAttn(nn.Module):
    """Reference per-token scan.  Same parameters as `ChunkedLinearAttn`."""

    def __init__(self, d, h, delta=False, rule=None):
        super().__init__()
        self.h, self.dh, self.delta = h, d // h, delta
        self.rule = rule or ("legacy-delta" if delta else "hebbian")
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wq = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.wg = nn.Linear(d, h)      # per-head retention gate
        self.ww = nn.Linear(d, h)      # per-head write gate
        nn.init.constant_(self.wg.bias, 1.0)

    def forward(self, x, sel=None):
        B, T, d = x.shape
        H, dh = self.h, self.dh
        k = self.wk(x).view(B, T, H, dh).transpose(1, 2)
        if self.rule in ("delta", "gated-delta"):
            k = F.normalize(k, dim=-1)
        v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
        q = self.wq(x).view(B, T, H, dh).transpose(1, 2)
        g = torch.sigmoid(self.wg(x)).transpose(1, 2)      # B,H,T
        w = torch.sigmoid(self.ww(x))                      # B,T,H
        if sel is not None:
            w = w * sel                                    # token-role mask
        w = w.transpose(1, 2)

        S = torch.zeros(B, H, dh, dh, device=x.device, dtype=x.dtype)
        prev = torch.zeros(B, H, dh, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            vt = v[:, :, t]
            if self.rule in ("delta", "legacy-delta"):
                err = vt - torch.einsum("bhij,bhj->bhi", S, prev)
                write = err.unsqueeze(-1) * prev.unsqueeze(-2)
                if self.rule == "delta":
                    S = S + w[:, :, t, None, None] * write
                else:
                    S = g[:, :, t, None, None] * S + w[:, :, t, None, None] * write
            elif self.rule == "gated-delta":
                decayed = g[:, :, t, None, None] * S
                err = vt - torch.einsum("bhij,bhj->bhi", decayed, prev)
                S = decayed + w[:, :, t, None, None] * err.unsqueeze(-1) * prev.unsqueeze(-2)
            else:
                write = vt.unsqueeze(-1) * prev.unsqueeze(-2)
                S = g[:, :, t, None, None] * S + w[:, :, t, None, None] * write
            outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, :, t]))
            prev = k[:, :, t]
        r = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, d)
        return self.o(r)


class Block(nn.Module):
    def __init__(self, d, h, dff, kind, delta=False, chunk=64, scan=False,
                 rope=False, rule="hebbian", fast=True, window=0):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        if kind == "softmax":
            self.attn = SoftmaxAttn(d, h, rope=rope)
        elif scan:
            self.attn = LinearAttn(d, h, delta, rule)
        else:
            self.attn = ChunkedLinearAttn(
                d, h, delta, chunk=chunk, rule=rule, fast=fast,
                window=window)
        self.mlp = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))

    def forward(self, x, sel=None):
        if sel is None:
            x = x + self.attn(self.ln1(x))
        else:
            x = x + self.attn(self.ln1(x), sel)
        return x + self.mlp(self.ln2(x))

    def forward_stream(self, x, state=None, sel=None, state_only=False,
                       chunk=None, valid=None):
        if state_only:
            # Only the recurrent state is needed; skip the read and the MLP.
            _, state = self.attn.forward_stream(
                self.ln1(x), state, sel, state_only=True, chunk=chunk,
                valid=valid)
            return x, state
        if sel is None:
            a, state = self.attn.forward_stream(
                self.ln1(x), state, chunk=chunk, valid=valid)
        else:
            a, state = self.attn.forward_stream(
                self.ln1(x), state, sel, chunk=chunk, valid=valid)
        x = x + a
        return x + self.mlp(self.ln2(x)), state


class LM(nn.Module):
    def __init__(self, vocab, d, h, n_layer, dff, kind, delta=False,
                 max_T=4096, chunk=64, scan=False, use_pos=True, rope=False,
                 rule="hebbian", fast=True, window=0, selector_shared=False):
        super().__init__()
        if window > 0 and (kind != "linear" or scan or rule != "hebbian"):
            raise ValueError(
                "window > 0 supports the chunked Hebbian linear arm only")
        self.vocab, self.chunk, self.use_pos = vocab, chunk, use_pos
        self.fast = fast
        self.window = window
        self.selector_shared = selector_shared
        self.E = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_T, d) if use_pos else None
        # One token-role selector, computed from the embedding and shared by
        # every block.  Token role is position-local, so layer 0 has all the
        # information; deeper layers would only add noise.  It starts at ~1
        # (bias 10, zero weights), so stage-1 training is unchanged.
        self.wn = None
        self.hard_selector = False
        self.selector_ste = False
        self.selector_threshold = 0.5
        if kind == "linear":
            # `selector_shared` emits one token-role logit broadcast to every
            # head instead of a separate logit per head.  Token role is a
            # scalar property of the token, and the per-head version let the
            # joint objective write a fact on only a subset of heads (enough
            # at short training length, then too little signal at 8K+).
            self.wn = nn.Linear(d, 1 if selector_shared else h)
            nn.init.zeros_(self.wn.weight)
            nn.init.constant_(self.wn.bias, 10.0)
        self.blocks = nn.ModuleList(
            [Block(d, h, dff, kind, delta, chunk, scan, rope, rule, fast,
                   window)
             for _ in range(n_layer)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def _selector(self, h):
        """Token-role mask from the embedding; hard at deployment.

        The sigmoid is computed in fp32 outside autocast on purpose.  The
        selector starts at `bias=10`, where fp16 rounds `sigmoid(10)` to
        exactly 1.0; its derivative `s(1-s)` then underflows to zero and the
        learnable selector receives **no gradient at all** under AMP.  That
        silently froze the task-loss stage-2 fit on a T4 (300 steps, gate
        pinned at 1.0).  Computing the gate in fp32 keeps the derivative
        (`4.5e-5`) alive.  The mask is cast to the write-gate dtype where it is
        applied, so the fp16 state math is unchanged.
        """
        if self.wn is None:
            return None
        with torch.autocast(device_type=h.device.type, enabled=False):
            logits = self.wn(h.float())
            sel = torch.sigmoid(logits)
        if self.selector_ste:
            # Straight-through hard gate: forward is the deployed 0/1 mask,
            # backward is the identity from the gate to the raw logit.  This
            # removes the soft-train / hard-deploy mismatch that let value
            # gates drift below 0.5 during joint training (they still wrote
            # enough for the short training filler, then vanished at deploy).
            hard = (sel > self.selector_threshold).to(sel.dtype)
            # Parenthesise: `hard + logits - logits.detach()` is left-associative
            # and rounds the forward value to 1.0000002 instead of exactly hard.
            sel = hard + (logits - logits.detach())
        if self.hard_selector:
            sel = (sel > self.selector_threshold).to(sel.dtype)
        return sel

    def forward(self, x, head_mask=None, pad_mask=None):
        """Full-sequence forward.

        `head_mask` (B, T) bool restricts the LM head and loss to the tokens
        that are actually scored.  The long-document task supervises only the
        query positions, so this skips a head over the whole document.  With
        `head_mask=None` every position is scored, as before.

        `pad_mask` (B, T) bool marks the **valid** tokens (True) of a padded
        batch.  On the linear arm the write gate is zeroed at pad positions,
        so the state is exactly the state of each unpadded row; on the dense
        arm trailing pads are already invisible to earlier queries because
        attention is causal.  Padded batches therefore match per-sequence
        execution exactly.
        """
        B, T = x.shape
        h = self.E(x)
        sel = self._selector(h)
        if sel is not None and pad_mask is not None:
            sel = sel * pad_mask.unsqueeze(-1).to(sel.dtype)
        if self.use_pos:
            h = h + self.pos(torch.arange(T, device=x.device))[None]
        for b in self.blocks:
            h = b(h, sel)
        h = self.lnf(h)
        if head_mask is not None:
            h = h[head_mask]
        return self.head(h)

    def forward_padded(self, x, lengths):
        """Score the last valid token of each padded row.

        `x` is (B, T) right-padded token ids and `lengths` is (B,) with values
        in 1..T.  Returns (B, vocab): the logits at `lengths[b] - 1`, computed
        exactly as an unpadded run of length `lengths[b]` would.
        """
        B, T = x.shape
        lengths = lengths.to(device=x.device, dtype=torch.long)
        ar = torch.arange(T, device=x.device)
        pad_mask = ar[None, :] < lengths[:, None]
        last = (lengths - 1).clamp(0, T - 1)
        head_mask = torch.zeros_like(pad_mask)
        head_mask.scatter_(1, last[:, None], True)
        out = self.forward(x, head_mask=head_mask, pad_mask=pad_mask)
        return out.reshape(B, -1)

    def forward_stream(self, x, states=None, last_only=False, pos_offset=0,
                       return_logits=True, state_only=True, chunk=None,
                       lengths=None):
        """Constant-memory forward for the linear arm.

        Feeds `x` through all layers in chunks, carrying one (S, prev) state
        per block.  Only the last chunk is kept when `last_only=True`, so peak
        memory does not grow with the number of tokens streamed.  With
        `return_logits=False` the head is skipped entirely, the intermediate
        hidden states are not collected, and the final block updates its state
        without computing a read or an MLP: useful for streaming a long
        document whose outputs are discarded.

        `chunk` overrides both the outer slice and the attention sub-chunk.
        The last block skips its read and intra-chunk term, and a larger chunk
        cuts launch overhead; the other blocks still pay an `O(C)` intra term,
        so the best C is measured, not assumed (128 on CPU).

        `lengths` (B,) supports a right-padded batch: tokens at positions
        `>= lengths[b]` write nothing (linear arm), so each row carries the
        state of its unpadded sequence.  A query fed after the padded block
        reads exactly the row's state.
        """
        B, T = x.shape
        if states is None:
            states = [None] * len(self.blocks)
        n_blocks = len(self.blocks)
        step = chunk or self.chunk
        outs = []
        for start in range(0, T, step):
            end = min(start + step, T)
            h = self.E(x[:, start:end])
            sel = self._selector(h)
            valid = None
            if lengths is not None:
                # Valid positions of each padded row: pads write nothing and
                # do not advance the carried previous key, so the state stays
                # exactly the unpadded row's state.
                pos = (torch.arange(start, end, device=x.device) + pos_offset)
                valid = pos[None, :] < lengths.to(x.device)[:, None]
                if sel is not None:
                    sel = sel * valid.unsqueeze(-1).to(sel.dtype)
            if self.use_pos:
                h = h + self.pos(
                    torch.arange(start, end, device=x.device) + pos_offset)[None]
            for i, b in enumerate(self.blocks):
                # Ingest only needs the state; the last block's read feeds
                # nothing (head skipped, no later layer), so skip it exactly.
                skip_read = (
                    (not return_logits) and state_only and (i == n_blocks - 1))
                h, states[i] = b.forward_stream(
                    h, states[i], sel, skip_read, chunk=chunk, valid=valid)
            if return_logits and (not last_only or end == T):
                outs.append(h)
        if not return_logits:
            return None, states
        h = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)
        return self.head(self.lnf(h)), states


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def get_text(max_chars):
    try:
        from datasets import load_dataset
        ds = load_dataset("roneneldan/TinyStories", split="train")
        chunks, total = [], 0
        for i in range(len(ds)):
            t = ds[i]["text"]
            chunks.append(t)
            total += len(t)
            if total >= max_chars:
                break
        txt = "".join(chunks)
        print(f"loaded TinyStories: {len(txt):,} chars")
    except Exception as e:                       # offline fallback
        print(f"TinyStories unavailable ({e}); using synthetic text")
        txt = ("the quick brown fox jumps over the lazy dog. "
               "a model that writes its own memory is a model that reads. ") * 100000
    return txt[:max_chars]


def encode(txt):
    return torch.tensor(list(txt.encode("utf-8")), dtype=torch.long)


def get_batch(data, T, B, gen, device):
    ix = torch.randint(0, len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([data[i:i + T] for i in ix]).to(device)
    y = torch.stack([data[i + 1:i + T + 1] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def evaluate(model, data, T, B, device, vocab, iters=20):
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, T, B, gen, device)
        total += F.cross_entropy(
            model(x).reshape(-1, vocab), y.reshape(-1)).item()
    model.train()
    return total / iters


# ---------------------------------------------------------------------------
def train_arm(kind, data, args, device, delta=False, seed=0, arm_name=None,
              rule="hebbian", rope=False, val_data=None):
    name = arm_name or ("softmax" if kind == "softmax" else rule)
    torch.manual_seed(seed)
    model = LM(256, args.d, args.h, args.layers, args.dff, kind,
               delta=delta, max_T=args.max_T, chunk=args.chunk,
               scan=args.scan, use_pos=not args.no_pos and not rope,
               rope=rope, rule=rule).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"\n[{name}] seed={seed} params={n:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = make_scaler(args.fp16 and device == "cuda")
    gen = torch.Generator().manual_seed(seed)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    tokens = 0
    for step in range(args.steps):
        x, y = get_batch(data, args.T, args.batch, gen, device)
        with autocast_ctx(args.fp16 and device == "cuda"):
            loss = F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        tokens += args.batch * args.T
        if step % 200 == 0 or step == args.steps - 1:
            print(f"  step {step:6d}  loss {loss.item():.3f}  {time.time()-t0:.0f}s")

    wall = time.time() - t0
    train_peak = peak_mb(device)

    if args.eval_T:
        eval_ts = [int(v) for v in args.eval_T.split(",")]
    else:
        eval_ts = [args.T, 2 * args.T, 4 * args.T]
        if not args.no_pos:
            eval_ts = [t for t in eval_ts if t <= args.max_T]
    eval_ts = sorted(set(eval_ts))

    print(f"  length generalisation (train T={args.T}):")
    val = {}
    eval_peak = {}
    for T in eval_ts:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            v = evaluate(model, val_data if val_data is not None else data,
                         T, args.eval_batch or max(1, args.batch // 2),
                         device, 256)
            val[str(T)] = v
            eval_peak[str(T)] = peak_mb(device)
            print(f"    T={T:5d}  val_loss {v:.3f}")
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                val[str(T)] = None
                eval_peak[str(T)] = peak_mb(device)
                print(f"    T={T:5d}  OOM")
                if device == "cuda":
                    torch.cuda.empty_cache()
            else:
                raise

    result = {
        "arm": name,
        "kind": kind,
        "rule": rule,
        "rope": rope,
        "seed": seed,
        "params": n,
        "steps": args.steps,
        "T_train": args.T,
        "batch": args.batch,
        "chunk": args.chunk,
        "scan": args.scan,
        "use_pos": model.use_pos,
        "val_tokens": len(val_data) if val_data is not None else len(data),
        "tokens": tokens,
        "wall_s": wall,
        "tokens_per_s": tokens / max(1e-9, wall),
        "train_loss": loss.item(),
        "train_peak_mb": train_peak,
        "val": val,
        "eval_peak_mb": eval_peak,
    }
    print(f"  {tokens/max(1e-9, wall):,.0f} tok/s  "
          f"peak {train_peak:.0f} MB  {wall:.0f}s")
    return result


def summarize(results):
    by_arm = {}
    for r in results:
        by_arm.setdefault(r["arm"], []).append(r)
    summary = {}
    for arm, rs in by_arm.items():
        entry = {"params": rs[0]["params"], "seeds": len(rs)}
        for key in ("train_loss", "wall_s", "tokens_per_s", "train_peak_mb"):
            vals = [r[key] for r in rs]
            entry[key] = {"mean": sum(vals) / len(vals),
                          "std": (sum((v - sum(vals) / len(vals)) ** 2
                                      for v in vals) / len(vals)) ** 0.5}
        entry["val"] = {}
        for t in rs[0]["val"]:
            vals = [r["val"][t] for r in rs if r["val"].get(t) is not None]
            if vals:
                m = sum(vals) / len(vals)
                s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5
                entry["val"][t] = {"mean": m, "std": s, "n": len(vals)}
        summary[arm] = entry
    return summary


def print_summary(summary):
    print("\n=== summary (mean over seeds) ===")
    for arm, e in summary.items():
        stages = "  ".join(
            f"T={t}: {v['mean']:.3f}" for t, v in sorted(
                e["val"].items(), key=lambda kv: int(kv[0])))
        print(f"{arm:18} params={e['params']:>10,}  "
              f"train={e['train_loss']['mean']:.3f}  {stages}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--max-T", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--h", type=int, default=6)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dff", type=int, default=1536)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--chars", type=int, default=20_000_000)
    ap.add_argument("--val-fraction", type=float, default=0.1,
                    help="fraction of the text stream held out for validation")
    ap.add_argument("--arms", default="softmax,rope,hebbian,delta,gated-delta")
    ap.add_argument("--chunk", type=int, default=64,
                    help="chunk size for the exact parallel kernel")
    ap.add_argument("--scan", action="store_true",
                    help="use the per-token reference scan instead of the kernel")
    ap.add_argument("--no-pos", action="store_true",
                    help="drop positional embeddings (allows length extrapolation)")
    ap.add_argument("--eval-T", default="",
                    help="comma-separated eval lengths, e.g. 256,512,1024,2048")
    ap.add_argument("--eval-batch", type=int, default=0,
                    help="eval batch size; default batch//2. Lower it to reach "
                         "long T on a dense arm, whose attention is O(T^2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", default="",
                    help="comma-separated seeds, overrides --seed")
    ap.add_argument("--out", default="",
                    help="write JSON results to this path")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps, args.T, args.max_T = 20, 128, 256
        args.d, args.h, args.layers, args.chars = 64, 4, 2, 200_000

    seeds = ([int(s) for s in args.seeds.split(",") if s]
             if args.seeds else [args.seed])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  fp16={args.fp16}  chunk={args.chunk}  "
          f"scan={args.scan}  pos={not args.no_pos}  seeds={seeds}")
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"gpu={torch.cuda.get_device_name(0)}  {p.total_memory/1e9:.1f}GB")

    data = encode(get_text(args.chars))
    val_start = int(len(data) * (1.0 - args.val_fraction))
    if not 0.0 < args.val_fraction < 1.0 or val_start <= args.T or len(data) - val_start <= 4 * args.T:
        raise ValueError("text split is too small for training or 4x-context validation")
    train_data, val_data = data[:val_start], data[val_start:]
    print(f"train_tokens={len(train_data):,}  val_tokens={len(val_data):,}")

    results = []
    supported_arms = {
        "softmax", "rope", "hebbian", "delta", "gated-delta",
        "palimpsest", "palimpsest-delta",
    }
    arms = [arm.strip() for arm in args.arms.split(",") if arm.strip()]
    invalid_arms = sorted(set(arms) - supported_arms)
    if not arms or invalid_arms:
        raise ValueError(f"unknown or empty --arms list: {invalid_arms or args.arms!r}")
    for seed in seeds:
        for arm in arms:
            kind = "softmax" if arm in ("softmax", "rope") else "linear"
            rule = {
                "palimpsest": "hebbian",
                "palimpsest-delta": "legacy-delta",
                "hebbian": "hebbian",
                "delta": "delta",
                "gated-delta": "gated-delta",
            }.get(arm, "hebbian")
            results.append(train_arm(
                kind, train_data, args, device,
                delta=(arm == "palimpsest-delta"),
                seed=seed, arm_name=arm, rule=rule, rope=(arm == "rope"),
                val_data=val_data))

    summary = summarize(results)
    print_summary(summary)

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "results": results,
                       "summary": summary}, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
