"""Fast isolation harness for the long-doc recall task.

Same task and recipe as `longdoc_qa.py`, but every dimension is overridable so
we can find *why* the T4-scale linear arm fails to learn when the smoke arm
succeeds.  Reports held-out accuracy at a fixed length while training, so a
plateau is obvious.

Usage:
  python diag_longdoc.py --n 32 --k 256 --d 128 --steps 600
  python diag_longdoc.py --n 8  --k 64  --d 64  --steps 600
"""

import argparse
import time

import torch
import torch.nn.functional as F

from t4_experiment import LM
from longdoc_qa import make_train_batch, make_eval_batch, fill_base


def build(args, vocab, device):
    rope = args.kind == "softmax"
    m = LM(vocab, args.d, args.h, args.layers, args.dff, args.kind,
           max_T=4096, chunk=args.chunk, use_pos=False, rope=rope).to(device)
    if args.kind == "linear":
        for b in m.blocks:
            b.attn.wg.bias.data.fill_(args.gate_bias)
            b.attn.ww.bias.data.fill_(args.write_bias)
    return m


@torch.no_grad()
def eval_acc(model, args, vocab, device, gen, L):
    N, K, FV = args.n, args.k, args.fv
    F = L - (2 * N + 1)
    if F < 0:
        return float("nan")
    correct = total = 0
    for _ in range(4):
        x, y = make_eval_batch(32, N, F, K, FV, gen, device)
        pred = model(x)[:, -1].argmax(-1)
        correct += (pred == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="linear",
                    choices=["linear", "softmax"])
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--fv", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--h", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dff", type=int, default=0)
    ap.add_argument("--f-train", type=int, default=0)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gate-bias", type=float, default=10.0)
    ap.add_argument("--write-bias", type=float, default=-4.0)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--curriculum", default="random",
                    choices=["random", "fixed", "staircase", "ramp",
                             "ramp_random"])
    ap.add_argument("--ramp-frac", type=float, default=0.2,
                    help="fraction of steps spent ramping 0->F_train before "
                         "switching to random filler (ramp_random mode)")
    ap.add_argument("--n-curriculum", action="store_true",
                    help="grow the number of facts 1->N over the first half "
                         "of training (learns the read with no cross-talk)")
    ap.add_argument("--n-ramp-frac", type=float, default=0.5)
    ap.add_argument("--warmup", type=float, default=0.0,
                    help="fraction of steps for a linear LR warmup")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.dff = args.dff or 4 * args.d
    args.f_train = args.f_train or 2 * args.n
    if args.h == 0:
        args.h = max(1, args.d // 64)

    device = "cpu"
    vocab = 2 * args.k + args.fv
    torch.manual_seed(args.seed)
    model = build(args, vocab, device)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"N={args.n} K={args.k} vocab={vocab} d={args.d} h={args.h} "
          f"L={args.layers} F_train={args.f_train} M={args.m} "
          f"params={nparam:,} cur={args.curriculum} lr={args.lr}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000)
    L_eval = 2 * args.n + args.f_train + 1
    stages = [0] + [min(args.f_train, 2 ** i) for i in range(3, 12)]
    stages = sorted(set(s for s in stages if s <= args.f_train))
    warm = max(1, int(args.warmup * args.steps))

    t0 = time.time()
    for step in range(args.steps):
        if step < warm:
            for g in opt.param_groups:
                g["lr"] = args.lr * (step + 1) / warm
        else:
            for g in opt.param_groups:
                g["lr"] = sched.get_last_lr()[0]
        if args.curriculum == "random":
            Ffill = int(torch.randint(0, args.f_train + 1, (1,)).item())
        elif args.curriculum == "staircase":
            idx = min(len(stages) - 1,
                      int(step / max(1.0, args.steps / len(stages))))
            Ffill = stages[idx]
        elif args.curriculum == "ramp":
            Ffill = int(args.f_train * min(1.0, step / max(1.0, 0.7 * args.steps)))
        elif args.curriculum == "ramp_random":
            rwarm = max(1, int(args.ramp_frac * args.steps))
            if step < rwarm:
                Ffill = int(args.f_train * step / rwarm)
            else:
                Ffill = int(torch.randint(0, args.f_train + 1, (1,)).item())
        else:
            Ffill = args.f_train
        n_cur, m_cur = args.n, args.m
        if args.n_curriculum:
            nfrac = min(1.0, step / max(1.0, args.n_ramp_frac * args.steps))
            # start at 2 so the first stage already has a distractor to
            # discriminate against, not a trivial copy-the-only-value task
            floor = min(2, args.n)
            n_cur = max(floor, int(floor + (args.n - floor) * nfrac))
            m_cur = min(args.m, n_cur)
        x, y, mask = make_train_batch(
            args.batch, n_cur, Ffill, m_cur, args.k, args.fv, gen, device)
        logits = model(x)
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.log_every == 0 or step == args.steps - 1:
            with torch.no_grad():
                pred = logits[mask].argmax(-1)
                bacc = (pred == y[mask]).float().mean().item()
                acc = eval_acc(model, args, vocab, device, gen, L_eval)
            print(f"  step {step:5d}  loss {loss.item():.3f}  "
                  f"batch {bacc:.2f}  eval@{L_eval} {acc:.2f}  "
                  f"{time.time()-t0:.0f}s")
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
