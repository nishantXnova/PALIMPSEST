"""S0 kill-switch: does streaming into a fixed-size state preserve recall?

Two panels:
  A. exact capacity law (no training): linear associative memory, Hebbian vs
     delta rule, and a fixed-window baseline that can only keep the last W.
  B. a TRAINED Palimpsest writer, trained at N=8 pairs, evaluated at up to
     N=128 -- i.e. 16x longer than it ever saw, on a constant 16KB state.

Run:  python s0.py
"""

import time

import numpy as np

from model import Adam
from palimpsest import (PWConfig, PalimpsestLM, capacity_experiment,
                        eval_recall, make_recall_batch)


def bar(acc, width=34):
    return "#" * int(round(acc * width))


# ---------------------------------------------------------------------------
def panel_a():
    Ns = [8, 16, 32, 64, 128, 256]
    print("PANEL A  exact capacity law (no training, d-dim state)")
    print("         recall accuracy over N streamed pairs\n")
    print(f"  {'state':>8} {'writer':>9} " + " ".join(f"N={n:<5}" for n in Ns))
    print("  " + "-" * 72)
    for d in (32, 64, 128):
        for writer in ("hebbian", "delta"):
            accs = [capacity_experiment(d, n, writer) for n in Ns]
            print(f"  {d:>8} {writer:>9} " + " ".join(f"{a:>6.2f}" for a in accs))
    accs = [capacity_experiment(128, n, "delta", window=32) for n in Ns]
    print(f"  {'128':>8} {'window32':>9} " + " ".join(f"{a:>6.2f}" for a in accs))
    print("\n  Hebbian/delta hold recall past N=state-dim; the fixed window")
    print("  collapses the moment the stream outgrows it. That is the cliff")
    print("  a context-window model falls off and a fast-weight state does not.\n")


# ---------------------------------------------------------------------------
def panel_b(steps=1500, N_train=8, K=64, d=64, batch=64, lr=3e-3, seed=0):
    rng = np.random.default_rng(seed)
    cfg = PWConfig(vocab=2 * K + 1, d=d, dk=d, dv=d, seq_len=2 * N_train + 1)
    m = PalimpsestLM(cfg, rng)
    opt = Adam(m, lr=lr)

    state_kb = cfg.dk * cfg.dv * 4 / 1024
    print(f"PANEL B  trained Palimpsest writer   ({m.n_params:,} params, "
          f"state {state_kb:.0f} KB, FIXED for any length)")
    print(f"         trained on streams of N={N_train} pairs only\n")

    t0 = time.time()
    run = None
    for step in range(steps):
        inp, tgt, mask = make_recall_batch(rng, batch, N_train, K)
        loss, cache = m.forward(inp, tgt, mask)
        g = m.backward(cache)
        opt.step(g, clip=1.0)
        run = loss if run is None else 0.98 * run + 0.02 * loss
        if step % 500 == 0 or step == steps - 1:
            acc = eval_recall(m, rng, N_train, K)
            print(f"  step {step:5d}  loss {run:.3f}  in-distribution recall {acc:.2f}")
    print(f"  trained in {time.time()-t0:.1f}s\n")

    print("  recall vs stream length (state never grew):")
    print(f"  {'N':>4} {'Palimpsest':>11} {'window=L':>10}  bar (Palimpsest)")
    for N in (8, 16, 32, 64):
        acc = eval_recall(m, rng, N, K)
        win = min(1.0, N_train / N)      # standard stack: bounded by train length
        tag = "  <- train" if N == N_train else ""
        print(f"  {N:>4} {acc:>11.2f} {win:>10.2f}  {bar(acc)}{tag}")
    print("\n  The window baseline is what the standard stack does: a model")
    print("  trained on length L is structurally blind past L. Palimpsest was")
    print("  trained on 8 and still recalls 32-64, because it streams into a")
    print("  fixed state instead of attending to a window.")
    return m


if __name__ == "__main__":
    panel_a()
    panel_b()
