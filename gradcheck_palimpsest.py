"""Finite-difference gradient check for the Palimpsest writer."""

import numpy as np

import palimpsest
palimpsest.DT = np.float64

from palimpsest import PWConfig, PalimpsestLM, make_recall_batch


def check(seed=0, n_probe=5):
    rng = np.random.default_rng(seed)
    cfg = PWConfig(vocab=17, d=8, dk=8, dv=8, seq_len=7)
    m = PalimpsestLM(cfg, rng)
    inp, tgt, mask = make_recall_batch(rng, B=3, N=3, K=8)

    loss, cache = m.forward(inp, tgt, mask)
    grads = m.backward(cache)

    eps = 1e-6
    worst, worst_key = 0.0, None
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

    ok = worst < 1e-4
    print(f"[{'PASS' if ok else 'FAIL'}] palimpsest writer  max rel err {worst:.2e}  "
          f"at {worst_key}")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if check() else 1)
