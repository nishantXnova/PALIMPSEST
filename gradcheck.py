"""Finite-difference gradient check for the hand-written transformer.

Run:  python gradcheck.py
Validates the analytic backward pass (incl. shared-layer accumulation) against
central differences in float64.
"""

import numpy as np

import model
model.DT = np.float64            # float32 is too noisy for finite differences

from budget import Config
from model import TinyGPT


def check(cfg, label, seed=0, n_probe=4):
    rng = np.random.default_rng(seed)
    m = TinyGPT(cfg, rng)
    B = 3
    inp = rng.integers(0, cfg.vocab, size=(B, cfg.seq_len))
    tgt = rng.integers(0, cfg.vocab, size=(B, cfg.seq_len))
    mask = np.zeros((B, cfg.seq_len))
    mask[:, 2] = 1.0

    loss, cache = m.forward(inp, tgt, mask)
    grads = m.backward(cache)

    eps = 1e-6
    worst = 0.0
    worst_key = None
    for key in m.p:
        p = m.p[key]
        flat = p.reshape(-1)
        probe = rng.choice(flat.size, size=min(n_probe, flat.size), replace=False)
        for j in probe:
            orig = flat[j]
            flat[j] = orig + eps
            lp, _ = m.forward(inp, tgt, mask)
            flat[j] = orig - eps
            lm, _ = m.forward(inp, tgt, mask)
            flat[j] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[key].reshape(-1)[j]
            err = abs(num - ana) / (abs(num) + abs(ana) + 1e-8)
            if err > worst:
                worst, worst_key = err, (key, int(j))

    status = "PASS" if worst < 1e-4 else "FAIL"
    print(f"[{status}] {label:28s} max rel err {worst:.2e}  at {worst_key}")
    return worst < 1e-4


def main():
    ok = True
    ok &= check(Config(2, 8, 2, 16, 12, 5), "dense L=2")
    ok &= check(Config(3, 8, 2, 16, 12, 5, share_layers=True), "shared L=3")
    ok &= check(Config(1, 16, 4, 32, 20, 5), "dense L=1 d=16")
    print("\nall good" if ok else "\nGRADIENT CHECK FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
