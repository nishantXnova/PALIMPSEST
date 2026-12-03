"""Equal-compute benchmark harness.

Modes
-----
  python bench.py --plan              # print the 10M / 50M configs + budgets
  python bench.py --scale smoke       # run a scaled-down (same 5x ratio) experiment
  python bench.py --scale smoke --tokens-small 200000 --seed 1

The smoke run trains a ~57K and a ~285K model (5x ratio) under an IDENTICAL
compute budget C.  The small arm therefore gets ~5x more tokens -- the exact
regime the "10M ~ 50M" claim lives in.  Both are scored on recall (capacity)
and reasoning (generalisation) separately.

Full-scale training of the 10M/50M configs needs torch + a GPU; the protocol
and accounting are identical, only the numbers change.
"""

import argparse
import json
import os
import time

import numpy as np

import tasks
from budget import (Config, budget_table, compute_for_chinchilla,
                    param_count, tokens_for_compute, train_flops_per_token)
from model import Adam, TinyGPT

BATCH = 16


# ---------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------
def smoke_cfgs(K):
    V = tasks.vocab_size(K)
    small = Config(2, 48, 4, 192, V, tasks.SEQ_LEN)
    big = Config(2, 108, 4, 432, V, tasks.SEQ_LEN)
    return small, big


def full_cfgs(K):
    V = tasks.vocab_size(K)
    small = Config(3, 512, 8, 2048, V, tasks.SEQ_LEN)   # ~9.5M
    big = Config(4, 1024, 16, 4096, V, tasks.SEQ_LEN)   # ~50M
    return small, big


def make_data(seed, K, n_facts, M):
    rng = np.random.default_rng(seed + 999)
    recall = tasks.RecallTask(rng, K=K, n_facts=n_facts)
    reason = tasks.ReasonTask(rng, M=M)
    return recall, reason


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def train_arm(name, cfg, compute, recall, reason, seed, lr, eval_every, verbose):
    rng = np.random.default_rng(seed)
    model = TinyGPT(cfg, rng)
    opt = Adam(model, lr=lr)
    N = model.n_params
    tokens = tokens_for_compute(cfg, compute)
    steps = max(1, int(tokens // (BATCH * tasks.SEQ_LEN)))

    t0 = time.time()
    run_loss = None
    history = []
    for step in range(steps):
        if step % 2 == 0:
            inp, tgt, mask = recall.sample(rng, BATCH)
        else:
            inp, tgt, mask = reason.sample(rng, BATCH)
        loss, cache = model.forward(inp, tgt, mask)
        grads = model.backward(cache)
        opt.step(grads, clip=1.0)
        run_loss = loss if run_loss is None else 0.98 * run_loss + 0.02 * loss

        if verbose and (step % eval_every == 0 or step == steps - 1):
            m = evaluate(model, recall, reason)
            history.append({"step": step, **m})
            print(f"  [{name}] step {step:5d}/{steps}  loss {run_loss:.3f}  "
                  f"recall {m['recall']:.2f}  reason-train {m['reason_train']:.2f}  "
                  f"reason-hold {m['reason_holdout']:.2f}")

    metrics = evaluate(model, recall, reason)
    dt = time.time() - t0
    return {
        "arm": name,
        "n_params": N,
        "tokens": tokens,
        "tokens_per_param": tokens / N,
        "steps": steps,
        "train_flops": tokens * train_flops_per_token(cfg),
        "wall_s": dt,
        **metrics,
        "history": history,
    }


def evaluate(model, recall, reason):
    return {
        "recall": tasks.accuracy(model, recall.all(), recall.score_idx),
        "reason_train": tasks.accuracy(model, reason.all_train(), reason.score_idx),
        "reason_holdout": tasks.accuracy(model, reason.all_holdout(), reason.score_idx),
    }


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def print_table(rows):
    print()
    hdr = f"{'arm':7} {'params':>10} {'tokens':>11} {'tok/par':>8} " \
          f"{'recall':>7} {'reason-T':>9} {'reason-H':>9} {'secs':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['arm']:7} {r['n_params']:>10,.0f} {r['tokens']:>11,.0f} "
              f"{r['tokens_per_param']:>8.1f} {r['recall']:>7.2f} "
              f"{r['reason_train']:>9.2f} {r['reason_holdout']:>9.2f} "
              f"{r['wall_s']:>7.1f}")
    print()


def cmd_plan(K, n_facts, M):
    small, big = full_cfgs(K)
    Ns, Nb = param_count(small), param_count(big)
    C = compute_for_chinchilla(Nb)
    print(f"Equal-compute plan  (ratio {Nb / Ns:.2f}x, big arm Chinchilla-optimal)\n")
    print(f"  small : {Ns:>12,.0f} params")
    print(f"  big   : {Nb:>12,.0f} params")
    print(f"  C     : {C:>12.3e} FLOPs\n")
    print(f"  {'arm':7} {'params':>12} {'tokens':>14} {'tok/param':>10}")
    for name, cfg in (("small", small), ("big", big)):
        t = budget_table(cfg, C)
        print(f"  {name:7} {t['n_params']:>12,.0f} {t['tokens']:>14,.3e} "
              f"{t['tokens_per_param']:>10.1f}")
    print("\n  The small arm gets ~5x the tokens. Same FLOPs, different allocation.")
    print("  A fair '10M ~ 50M' result must win on reason-H, NOT only on recall.")
    print("  Run this on a GPU with torch; the protocol below is scale-free.")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["smoke", "full"], default="smoke")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokens-small", type=int, default=120000,
                    help="tokens the SMALL arm gets; sets the compute budget C")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--n-facts", type=int, default=64)
    ap.add_argument("--M", type=int, default=7)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    if args.plan:
        cmd_plan(args.K, args.n_facts, args.M)
        return

    if args.scale == "smoke":
        small, big = smoke_cfgs(args.K)
        n_facts = args.n_facts
    else:
        small, big = full_cfgs(args.K)
        n_facts = 4096
        print("WARNING: full scale in pure NumPy is infeasible on CPU. "
              "Use --plan, or port the engine to torch on a GPU.")

    recall, reason = make_data(args.seed, args.K, n_facts, args.M)
    C = train_flops_per_token(small) * args.tokens_small

    print(f"equal compute C = {C:.3e} FLOPs")
    print(f"data: {n_facts} recall facts, modular-add M={args.M} "
          f"({len(reason.train)} train / {len(reason.holdout)} held-out)\n")

    eval_every = max(1, int((args.tokens_small // (BATCH * tasks.SEQ_LEN)) // 5))
    rows = []
    for name, cfg in (("small", small), ("big", big)):
        print(f"training {name} ({param_count(cfg):,.0f} params)...")
        rows.append(train_arm(name, cfg, C, recall, reason, args.seed,
                              args.lr, eval_every, verbose=not args.quiet))

    print_table(rows)

    # headline: does the small arm reach the big arm's capability?
    s, b = rows
    print(f"recall      small {s['recall']:.2f}  vs big {b['recall']:.2f}   "
          f"(gap {s['recall'] - b['recall']:+.2f})")
    print(f"reasoning-H small {s['reason_holdout']:.2f}  vs big "
          f"{b['reason_holdout']:.2f}   (gap {s['reason_holdout'] - b['reason_holdout']:+.2f})")
    print("\nRecall = capacity wall (Shannon). Reasoning-H = capability wall.")

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.scale}_seed{args.seed}.json")
    with open(path, "w") as f:
        json.dump({"compute": C, "scale": args.scale, "seed": args.seed,
                   "rows": rows}, f, indent=2)
    print(f"\nsaved -> {path}")


if __name__ == "__main__":
    main()
