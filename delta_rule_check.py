"""What the delta rule actually buys: an overwrite fix, not extra capacity.

Three checks, all NumPy and exact (no training):

  1. chunked gated delta == sequential scan (out and final state), including
     T not divisible by the chunk;
  2. raw capacity on a d=64 associative state: Hebbian vs delta;
  3. key rewriting: keys recur with new values, recall must return the latest.

Check 2 is the surprising one: delta is NOT higher capacity. It behaves like a
projection and starts overwriting older memories once N > d. Check 3 is the
real reason to use it: Hebbian accumulates both old and new values and
collapses under rewrites; delta subtracts the old value first and holds.

Run:  python delta_rule_check.py
"""

import numpy as np


# ---------------------------------------------------------------------------
# chunked gated delta rule
# ---------------------------------------------------------------------------
def scan_delta(q, k, v, a, b, S0=None):
    """Per-token reference. S is (dv, dk); keys are unit-norm."""
    T, dk = k.shape
    dv = v.shape[1]
    S = np.zeros((dv, dk)) if S0 is None else S0.copy()
    out = np.empty((T, dv))
    for t in range(T):
        S = a[t] * S
        S = S + b[t] * np.outer(v[t] - S @ k[t], k[t])
        out[t] = S @ q[t]
    return out, S


def chunk_delta(q, k, v, a, b, C=64, S0=None):
    """Same recurrence, in chunks, with one triangular solve per chunk."""
    T, dk = k.shape
    dv = v.shape[1]
    S = np.zeros((dv, dk)) if S0 is None else S0.copy()
    out = np.empty((T, dv))
    for s in range(0, T, C):
        e = min(s + C, T)
        n = e - s
        Q, K, V, A, B = q[s:e], k[s:e], v[s:e], a[s:e], b[s:e]
        g = np.cumsum(np.log(A))
        gam = np.exp(g)
        G = np.exp(g[:, None] - g[None, :])
        low = np.tril(np.ones((n, n)), -1)
        L = (K @ K.T) * G * low
        Tm = np.linalg.solve(np.eye(n) + B[:, None] * L, np.diag(B))
        D = Tm @ (V - gam[:, None] * (K @ S.T))
        M = (Q @ K.T) * G * np.tril(np.ones((n, n)))
        out[s:e] = gam[:, None] * (Q @ S.T) + M @ D
        S = gam[-1] * S + D.T @ (K * np.exp(g[-1] - g)[:, None])
    return out, S


# ---------------------------------------------------------------------------
# checks
# ---------------------------------------------------------------------------
def check_equivalence():
    rng = np.random.default_rng(0)
    cases = [(200, 16, 16, 32), (500, 32, 24, 64), (257, 8, 8, 16)]
    worst = 0.0
    for T, dk, dv, C in cases:
        q = rng.standard_normal((T, dk))
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        k = rng.standard_normal((T, dk))
        k /= np.linalg.norm(k, axis=1, keepdims=True)
        v = rng.standard_normal((T, dv))
        a = rng.uniform(0.9, 1.0, T)
        b = rng.uniform(0.1, 1.0, T)
        o1, S1 = scan_delta(q, k, v, a, b)
        o2, S2 = chunk_delta(q, k, v, a, b, C)
        ey = np.abs(o1 - o2).max() / max(1e-8, np.abs(o1).max())
        es = np.abs(S1 - S2).max() / max(1e-8, np.abs(S1).max())
        worst = max(worst, ey, es)
        print(f"  T={T:3d} dk={dk:2d} C={C:2d}  "
              f"out_err={ey:.2e}  state_err={es:.2e}")
    assert worst < 1e-10, worst
    print(f"  chunked delta == scan (worst {worst:.1e})\n")


def check_capacity(trials=20):
    """One-hot values, decode by argmax. Keys are distinct within a stream."""
    rng = np.random.default_rng(1)
    d, V = 64, 64
    eye = np.eye(V)
    Ns = [16, 32, 64, 128, 256]
    print(f"  state d={d}, one-hot values | N: " +
          "  ".join(f"{n:4d}" for n in Ns))
    for name in ("hebbian", "delta"):
        row = []
        for N in Ns:
            ok = 0.0
            for _ in range(trials):
                k = rng.standard_normal((N, d))
                k /= np.linalg.norm(k, axis=1, keepdims=True)
                lab = rng.integers(0, V, N)
                v = eye[lab]
                if name == "hebbian":
                    S = v.T @ k
                else:
                    _, S = chunk_delta(k, k, v, np.ones(N), np.ones(N), C=32)
                pred = (k @ S.T).argmax(1)
                ok += (pred == lab).mean()
            row.append(ok / trials)
        print(f"  {name:>8}" + " " * 18 + "  ".join(f"{x:4.2f}" for x in row))
    print()


def check_overwrite(trials=20):
    """M distinct keys, each rewritten R times; recall the latest value."""
    rng = np.random.default_rng(2)
    d, V, M = 64, 64, 24
    eye = np.eye(V)
    Rs = [1, 2, 4, 8]
    print(f"  {M} keys rewritten R times | R: " +
          "  ".join(f"{r:4d}" for r in Rs))
    for name in ("hebbian", "delta"):
        row = []
        for R in Rs:
            ok = 0.0
            for _ in range(trials):
                K0 = rng.standard_normal((M, d))
                K0 /= np.linalg.norm(K0, axis=1, keepdims=True)
                idx = np.concatenate([rng.permutation(M) for _ in range(R)])
                k = K0[idx]
                lab = rng.integers(0, V, len(idx))
                v = eye[lab]
                if name == "hebbian":
                    S = v.T @ k
                else:
                    _, S = chunk_delta(k, k, v, np.ones(len(idx)),
                                       np.ones(len(idx)), C=32)
                last = {}
                for i, j in enumerate(idx):
                    last[j] = lab[i]
                pred = (K0 @ S.T).argmax(1)
                ok += np.mean([pred[j] == last[j] for j in range(M)])
            row.append(ok / trials)
        print(f"  {name:>8}" + " " * 27 + "  ".join(f"{x:4.2f}" for x in row))
    print()


if __name__ == "__main__":
    print("1. Chunked gated delta vs sequential scan")
    check_equivalence()
    print("2. Raw capacity (no training)")
    check_capacity()
    print("3. Key rewriting (the delta advantage)")
    check_overwrite()
    print("DONE")
