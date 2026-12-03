"""Robustness + extrapolation for the recurrent Palimpsest chain model.

The headline run (chain.py) suggested the model learns a composable operator:
train on depths 0..4, solve depths 1..8.  Before believing it, this checks:

  * 3 seeds, so it is not a lucky initialisation
  * extrapolation to depth 15 (V=8, so pi has order <= 15 -- still non-trivial)
  * the extreme: supervise ONLY depth 1 (one hop) and see if it still composes
  * a harder graph: V=16

Run:  python robust_chain.py
"""

import time

import numpy as np

import chain


def run(mode, seed, V, ds, L_max, steps=1500, depths=range(1, 16)):
    if mode == "multi":
        m, cfg = chain.train(V=V, L_max=L_max, steps=steps, d=32, ds=ds,
                             lr=5e-3, seed=seed, verbose=False)
    else:                                    # mode == "single@k"
        k = int(mode.split("@")[1])
        m, cfg = chain.train(V=V, L_max=L_max, steps=steps, d=32, ds=ds,
                             lr=5e-3, seed=seed, single_depth=k, verbose=False)
    rng = np.random.default_rng(12345)
    ev = chain.accuracy_all(m, rng, V, list(depths), B=512)
    return m, ev


def summarize(tag, results, depths):
    """results: list of dict depth->acc (one per seed)."""
    arr = np.array([[r[L] for L in depths] for r in results])   # seeds x depths
    mean, lo = arr.mean(axis=0), arr.min(axis=0)
    print(f"\n{tag}")
    print("    " + " ".join(f"L{L:<2d}" for L in depths))
    print("  m " + " ".join(f"{v:.2f}" for v in mean))
    print("  lo" + " ".join(f"{v:.2f}" for v in lo))
    return mean


if __name__ == "__main__":
    import sys

    part = sys.argv[1] if len(sys.argv) > 1 else "v8"
    depths = list(range(1, 16))
    seeds = [0, 1, 2]

    if part == "v8":
        for mode in ("multi", "single@4", "single@1"):
            t = time.time()
            res = []
            for s in seeds:
                m, ev = run(mode, s, V=8, ds=32, L_max=4, steps=1500)
                res.append(ev)
            summarize(f"[V=8] mode={mode}  ({time.time()-t:.0f}s, "
                      f"{m.n_params:,} params)", res, depths)

    else:                                    # harder graph
        import json
        t = time.time()
        res = []
        for s in seeds[:2]:
            m, ev = run("multi", s, V=16, ds=64, L_max=6, steps=2000,
                        depths=range(1, 11))
            res.append(ev)
            with open("robust_v16.json", "w") as f:
                json.dump([{str(k): v for k, v in r.items()} for r in res], f)
            print(f"  seed {s} done: " +
                  " ".join(f"L{k}:{v:.2f}" for k, v in ev.items()), flush=True)
        summarize(f"[V=16, ds=64] mode=multi  ({time.time()-t:.0f}s, "
                  f"{m.n_params:,} params)", res, list(range(1, 11)))

