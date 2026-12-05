"""Can a model overfit a single long-doc batch?

If even one fixed batch cannot be driven to ~1.0, the failure is in the
architecture / initialisation, not the curriculum or dataset size.  If it can,
the task is learnable and the question is optimisation budget.

    python overfit_test.py --d 448 --h 7 --layers 4 --dff 1792 --n 8
    python overfit_test.py --d 128 --h 4 --layers 2 --n 8
"""

import argparse

import torch
import torch.nn.functional as F

from t4_experiment import LM
from longdoc_qa import make_train_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=448)
    ap.add_argument("--h", type=int, default=7)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dff", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--fv", type=int, default=8)
    ap.add_argument("--f", type=int, default=32)
    ap.add_argument("--m", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--write-bias", type=float, default=-4.0)
    ap.add_argument("--gate-bias", type=float, default=10.0)
    ap.add_argument("--chunk", type=int, default=64)
    args = ap.parse_args()
    args.dff = args.dff or 4 * args.d

    vocab = 2 * args.k + args.fv
    torch.manual_seed(0)
    model = LM(vocab, args.d, args.h, args.layers, args.dff, "linear",
               max_T=4096, chunk=args.chunk, use_pos=False).to("cpu")
    for b in model.blocks:
        b.attn.wg.bias.data.fill_(args.gate_bias)
        b.attn.ww.bias.data.fill_(args.write_bias)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"d={args.d} L={args.layers} N={args.n} F={args.f} "
          f"params={nparam:,} vocab={vocab}")

    gen = torch.Generator().manual_seed(1)
    x, y, mask = make_train_batch(
        args.batch, args.n, args.f, args.m, args.k, args.fv, gen, "cpu")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    for step in range(args.steps):
        logits = model(x)
        loss = F.cross_entropy(logits[mask], y[mask])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == args.steps - 1:
            with torch.no_grad():
                acc = (logits[mask].argmax(-1) == y[mask]).float().mean().item()
            print(f"  step {step:4d}  loss {loss.item():.3f}  acc {acc:.2f}")
    print("overfit check done")


if __name__ == "__main__":
    main()
