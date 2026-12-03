"""Finite-difference gradient check for the recurrent ChainModel."""

import numpy as np

import chain
chain.DT = np.float64

from chain import ChainConfig, ChainModel, make_chain_batch


def check(seed=0, n_probe=5):
    rng = np.random.default_rng(seed)
    V = 5
    cfg = ChainConfig(vocab=V + 1, d=8, ds=8, seq_len=2 * V + 2)
    m = ChainModel(cfg, 2, rng)
    x, ans = make_chain_batch(rng, B=3, V=V, L_max=2)   # multi-depth targets

    loss, cache = m.forward(x, ans)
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
            lp, _ = m.forward(x, ans)
            flat[j] = orig - eps
            lm, _ = m.forward(x, ans)
            flat[j] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[key].reshape(-1)[j]
            err = abs(num - ana) / (abs(num) + abs(ana) + 1e-8)
            if err > worst:
                worst, worst_key = err, (key, int(j))

    ok = worst < 1e-4
    print(f"[{'PASS' if ok else 'FAIL'}] chain model  max rel err {worst:.2e}  at {worst_key}")
    return ok


def check_single(seed=0, n_probe=5):
    """Same check, but with a 1-D target (supervise only the last depth)."""
    rng = np.random.default_rng(seed)
    V = 5
    cfg = ChainConfig(vocab=V + 1, d=8, ds=8, seq_len=2 * V + 2)
    m = ChainModel(cfg, 3, rng)
    x, ans = make_chain_batch(rng, B=3, V=V, L_max=3)
    ans = ans[:, 3]                                   # single depth-3 target

    loss, cache = m.forward(x, ans)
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
            lp, _ = m.forward(x, ans)
            flat[j] = orig - eps
            lm, _ = m.forward(x, ans)
            flat[j] = orig
            num = (lp - lm) / (2 * eps)
            ana = grads[key].reshape(-1)[j]
            err = abs(num - ana) / (abs(num) + abs(ana) + 1e-8)
            if err > worst:
                worst, worst_key = err, (key, int(j))

    ok = worst < 1e-4
    print(f"[{'PASS' if ok else 'FAIL'}] chain single-depth  max rel err "
          f"{worst:.2e}  at {worst_key}")
    return ok


if __name__ == "__main__":
    ok = check() & check_single()
    raise SystemExit(0 if ok else 1)
