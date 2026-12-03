"""PyTorch port of the Palimpsest writer, for the Colab T4.

IMPORTANT: this file could NOT be executed in the dev environment (no torch,
no GPU). It is a faithful line-by-line translation of `palimpsest.py`, whose
backward pass is finite-difference checked to 4e-7. Treat it as a reference;
run `python palimpsest_torch.py --smoke` on the T4 before any long run.

T4 (Turing, SM 7.5) notes
  * NO bf16. Use fp16 + GradScaler.
  * torch.compile is unreliable on Turing -> stay eager.
  * The Python scan below is correct but slow. For the real run replace it
    with a chunked kernel (`fla` / Triton, which supports SM75). The scan is
    here so the reference is obviously correct, not fast.

Usage on Colab:
  !python palimpsest_torch.py --smoke          # 50-step sanity run
  !python palimpsest_torch.py --steps 20000    # real run, checkpoints to Drive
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


class PWConfig:
    def __init__(self, vocab, d, dk, dv, seq_len, delta=False):
        self.vocab, self.d, self.dk, self.dv = vocab, d, dk, dv
        self.seq_len, self.delta = seq_len, delta


class PalimpsestLM(nn.Module):
    def __init__(self, cfg: PWConfig):
        super().__init__()
        self.cfg = cfg
        d, dk, dv, V = cfg.d, cfg.dk, cfg.dv, cfg.vocab
        self.E = nn.Embedding(V, d)
        self.Wk = nn.Linear(d, dk, bias=False)
        self.Wv = nn.Linear(d, dv, bias=False)
        self.Wq = nn.Linear(d, dk, bias=False)
        self.Wout = nn.Linear(dv, V, bias=False)
        self.wg = nn.Linear(d, 1)          # retention gate
        self.ww = nn.Linear(d, 1)          # write gate
        nn.init.normal_(self.E.weight, std=0.02)
        for m in (self.Wk, self.Wv, self.Wq, self.Wout):
            nn.init.normal_(m.weight, std=1.0 / math.sqrt(d))
        nn.init.constant_(self.wg.bias, 1.0)   # start by retaining
        nn.init.constant_(self.ww.bias, 0.0)

    def forward(self, x):
        cfg = self.cfg
        B, T = x.shape
        e = self.E(x)                      # B,T,d
        k = self.Wk(e)                     # B,T,dk
        v = self.Wv(e)                     # B,T,dv
        q = self.Wq(e)                     # B,T,dk
        g = torch.sigmoid(self.wg(e)).squeeze(-1)   # B,T
        w = torch.sigmoid(self.ww(e)).squeeze(-1)   # B,T

        S = torch.zeros(B, cfg.dv, cfg.dk, device=x.device, dtype=e.dtype)
        prev = torch.zeros(B, cfg.dk, device=x.device, dtype=e.dtype)
        outs = []
        for t in range(T):
            if cfg.delta:
                # error-correcting write: S <- g S + w (v - S prev) prev^T
                err = v[:, t] - torch.bmm(S, prev.unsqueeze(-1)).squeeze(-1)
                write = err.unsqueeze(-1) * prev.unsqueeze(1)
            else:
                # Hebbian write: S <- g S + w (v prev^T)
                write = v[:, t].unsqueeze(-1) * prev.unsqueeze(1)
            S = g[:, t, None, None] * S + w[:, t, None, None] * write
            outs.append(torch.bmm(S, q[:, t].unsqueeze(-1)).squeeze(-1))
            prev = k[:, t]
        r = torch.stack(outs, dim=1)       # B,T,dv
        return self.Wout(r)                # B,T,V


# ---------------------------------------------------------------------------
# synthetic streaming recall (same as the NumPy task)
# ---------------------------------------------------------------------------
def make_recall_batch(gen, B, N, K, device):
    keys = torch.argsort(torch.rand(B, K, generator=gen, device=device), dim=1)[:, :N] + 1
    vals = torch.randint(K + 1, 2 * K + 1, (B, N), generator=gen, device=device)
    qidx = torch.randint(0, N, (B,), generator=gen, device=device)
    full = torch.empty(B, 2 * N + 2, dtype=torch.long, device=device)
    full[:, 0:2 * N:2] = keys
    full[:, 1:2 * N:2] = vals
    full[:, 2 * N] = keys[torch.arange(B, device=device), qidx]
    full[:, 2 * N + 1] = vals[torch.arange(B, device=device), qidx]
    return full[:, :-1], full[:, 1:]


@torch.no_grad()
def eval_recall(model, gen, N, K, B=256, device="cuda"):
    model.eval()
    correct = total = 0
    for _ in range(4):
        x, y = make_recall_batch(gen, B // 4, N, K, device)
        pred = model(x)[:, -1].argmax(-1)
        correct += (pred == y[:, -1]).sum().item()
        total += y.shape[0]
    model.train()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--N", type=int, default=8)
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--delta", action="store_true")
    ap.add_argument("--fp16", action="store_true", help="T4: use fp16 + GradScaler")
    ap.add_argument("--ckpt", default="/content/drive/MyDrive/palimpsest.pt")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.steps = min(args.steps, 50)
        args.d, args.dk = 64, 64

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}  fp16={args.fp16}  delta={args.delta}")
    if device == "cuda":
        print(f"gpu={torch.cuda.get_device_name(0)}  "
              f"mem={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    cfg = PWConfig(vocab=2 * args.K + 1, d=args.d, dk=args.d, dv=args.d,
                   seq_len=2 * args.N + 1, delta=args.delta)
    model = PalimpsestLM(cfg).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"params={n:,}  state={cfg.dk*cfg.dv*4/1024:.0f}KB")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = make_scaler(args.fp16 and device == "cuda")
    gen = torch.Generator(device=device).manual_seed(0)

    t0 = time.time()
    for step in range(args.steps):
        x, y = make_recall_batch(gen, args.batch, args.N, args.K, device)
        with autocast_ctx(args.fp16 and device == "cuda"):
            logits = model(x)
            loss = F.cross_entropy(logits[:, -1], y[:, -1])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 100 == 0 or step == args.steps - 1:
            acc = eval_recall(model, gen, args.N, args.K, device=device)
            print(f"step {step:6d}  loss {loss.item():.3f}  recall@{args.N} {acc:.2f}  "
                  f"{time.time()-t0:.0f}s")

    print("\nlength extrapolation:")
    for N in (args.N, 2 * args.N, 4 * args.N):
        if N > args.K:
            break
        print(f"  N={N:3d}  acc {eval_recall(model, gen, N, args.K, device=device):.2f}")

    if args.ckpt:
        os.makedirs(os.path.dirname(args.ckpt), exist_ok=True)
        torch.save(model.state_dict(), args.ckpt)
        print(f"saved -> {args.ckpt}")


if __name__ == "__main__":
    main()
