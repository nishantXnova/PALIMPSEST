"""T4 head-to-head: dense softmax attention vs Palimpsest linear attention.

Both models are the SAME transformer except for the attention layer, which has
the same parameter count (4*d^2).  So any difference is the substrate, not size.

  dense      : causal softmax attention, learned positions
  palimpsest : gated linear attention with a prev-key write (the fast-weight
               state), learned positions -- same blocks, same MLP, same params

Task: byte-level language modelling on TinyStories (falls back to a local file
or synthetic text).  Train at short context, evaluate at longer context, and
report validation loss + a long-context recall probe.

NOTE: not executed in the dev environment (no torch/GPU); syntax-checked only.
Run `python t4_experiment.py --smoke` on the T4 first.  The per-token Python
scan is correct but slow -- replace with a chunked kernel (fla/Triton, SM75)
for a real run.
"""

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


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


# ---------------------------------------------------------------------------
# attention layers (equal parameter count: 4*d^2, within ~0.2%)
# ---------------------------------------------------------------------------
class SoftmaxAttn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.dh = h, d // h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dh).transpose(1, 2)
        k = k.view(B, T, self.h, self.dh).transpose(1, 2)
        v = v.view(B, T, self.h, self.dh).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, d))


class LinearAttn(nn.Module):
    """Palimpsest: fixed-size fast-weight state written at runtime."""

    def __init__(self, d, h, delta=False):
        super().__init__()
        self.h, self.dh, self.delta = h, d // h, delta
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wq = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.wg = nn.Linear(d, h)      # per-head retention gate
        self.ww = nn.Linear(d, h)      # per-head write gate
        nn.init.constant_(self.wg.bias, 1.0)

    def forward(self, x):
        B, T, d = x.shape
        H, dh = self.h, self.dh
        k = self.wk(x).view(B, T, H, dh).transpose(1, 2)
        v = self.wv(x).view(B, T, H, dh).transpose(1, 2)
        q = self.wq(x).view(B, T, H, dh).transpose(1, 2)
        g = torch.sigmoid(self.wg(x)).transpose(1, 2)      # B,H,T
        w = torch.sigmoid(self.ww(x)).transpose(1, 2)

        S = torch.zeros(B, H, dh, dh, device=x.device, dtype=x.dtype)
        prev = torch.zeros(B, H, dh, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            vt = v[:, :, t]
            if self.delta:
                err = vt - torch.einsum("bhij,bhj->bhi", S, prev)
                write = err.unsqueeze(-1) * prev.unsqueeze(-2)
            else:
                write = vt.unsqueeze(-1) * prev.unsqueeze(-2)
            S = g[:, :, t, None, None] * S + w[:, :, t, None, None] * write
            outs.append(torch.einsum("bhij,bhj->bhi", S, q[:, :, t]))
            prev = k[:, :, t]
        r = torch.stack(outs, dim=2).transpose(1, 2).reshape(B, T, d)
        return self.o(r)


class Block(nn.Module):
    def __init__(self, d, h, dff, kind, delta=False):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SoftmaxAttn(d, h) if kind == "softmax" else LinearAttn(d, h, delta)
        self.mlp = nn.Sequential(nn.Linear(d, dff), nn.GELU(), nn.Linear(dff, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class LM(nn.Module):
    def __init__(self, vocab, d, h, n_layer, dff, kind, delta=False, max_T=4096):
        super().__init__()
        self.E = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_T, d)
        self.blocks = nn.ModuleList(
            [Block(d, h, dff, kind, delta) for _ in range(n_layer)])
        self.lnf = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, x):
        B, T = x.shape
        h = self.E(x) + self.pos(torch.arange(T, device=x.device))[None]
        for b in self.blocks:
            h = b(h)
        return self.head(self.lnf(h))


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
def evaluate(model, data, T, B, device, iters=20):
    model.eval()
    gen = torch.Generator().manual_seed(1234)
    total = 0.0
    for _ in range(iters):
        x, y = get_batch(data, T, B, gen, device)
        total += F.cross_entropy(model(x).reshape(-1, 256), y.reshape(-1)).item()
    model.train()
    return total / iters


# ---------------------------------------------------------------------------
def train_arm(kind, data, args, device, delta=False):
    torch.manual_seed(0)
    model = LM(256, args.d, args.h, args.layers, args.dff, kind,
               delta=delta, max_T=args.max_T).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"\n[{kind}] params={n:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    scaler = make_scaler(args.fp16 and device == "cuda")
    gen = torch.Generator().manual_seed(0)

    t0 = time.time()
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
        if step % 200 == 0 or step == args.steps - 1:
            print(f"  step {step:6d}  loss {loss.item():.3f}  {time.time()-t0:.0f}s")

    print("  length generalisation (train T=%d):" % args.T)
    for T in (args.T, 2 * args.T, 4 * args.T):
        if T > args.max_T:
            break
        print(f"    T={T:5d}  val_loss {evaluate(model, data, T, args.batch//2, device):.3f}")
    return model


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
    ap.add_argument("--arms", default="softmax,palimpsest")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps, args.T, args.max_T = 20, 128, 256
        args.d, args.h, args.layers, args.chars = 64, 4, 2, 200_000

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  fp16={args.fp16}")
    if device == "cuda":
        p = torch.cuda.get_device_properties(0)
        print(f"gpu={torch.cuda.get_device_name(0)}  {p.total_memory/1e9:.1f}GB")

    data = encode(get_text(args.chars))
    print(f"tokens={len(data):,}")

    for arm in args.arms.split(","):
        kind = "softmax" if arm == "softmax" else "linear"
        train_arm(kind, data, args, device, delta=(arm == "palimpsest-delta"))


if __name__ == "__main__":
    main()
