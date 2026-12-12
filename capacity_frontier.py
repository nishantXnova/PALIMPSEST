"""Where the state runs out, and what actually moves the wall.

Two CPU experiments, NumPy, exact (no training), reproducible in ~2 minutes.

A. FRONTIER. Exact key-value recall on a single d x d associative state as a
   function of state dimension D and stream length N, for Hebbian and delta
   writes with one-hot values. The question is whether the N=64 / 0.45 point in
   control_dense.py is a property of the substrate or of that particular fit.
   We fit the capacity at 90% recall against D. If capacity tracks D, the wall
   is rank (information theory) and the fix is dimension, heads, or a register
   -- not a new write rule.

B. REGISTER. A verbatim stream of L random symbols, recalled at every distance
   from the end. State-only read versus state plus a bounded exact register of
   the last R tokens. This is the shape of the hybrid: the state carries
   compressed long-range memory, the register carries exact recent memory.

Run:  python capacity_frontier.py
"""

from __future__ import annotations

import numpy as np

from delta_rule_check import chunk_delta

SEED = 7

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def hebbian_state(k: np.ndarray, v: np.ndarray) -> np.ndarray:
    return v.T @ k


def delta_state(k: np.ndarray, v: np.ndarray, c: int = 32) -> np.ndarray:
    _, s = chunk_delta(k, k, v, np.ones(len(k)), np.ones(len(k)), C=c)
    return s


def write(rule: str, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    if rule == "hebbian":
        return hebbian_state(k, v)
    if rule == "delta":
        return delta_state(k, v)
    raise ValueError(rule)


def recall_at(rule: str, d: int, n: int, trials: int, rng: np.random.Generator) -> float:
    """Mean exact-match accuracy over `trials` random streams of n pairs."""
    eye = np.eye(d)
    acc = 0.0
    for _ in range(trials):
        k = unit(rng.standard_normal((n, d)))
        lab = rng.integers(0, d, n)
        s = write(rule, k, eye[lab])
        pred = (k @ s.T).argmax(1)
        acc += float((pred == lab).mean())
    return acc / trials


# ---------------------------------------------------------------------------
# A. capacity frontier
# ---------------------------------------------------------------------------


def frontier(
    dims=(32, 64, 128, 256),
    lengths=(16, 32, 64, 128, 256, 512, 1024),
    trials=6,
) -> dict:
    rng = np.random.default_rng(SEED)
    table = {}
    print(f"A. exact recall | values one-hot | {trials} trials/stream")
    header = "  rule     D  " + "".join(f"{n:>7d}" for n in lengths)
    print(header)
    for rule in ("hebbian", "delta"):
        for d in dims:
            row = [recall_at(rule, d, n, trials, rng) for n in lengths]
            table[(rule, d)] = row
            cells = "".join(
                f"{x:>7.2f}" if x >= 0.10 else f"{x:>7.2f}" for x in row
            )
            print(f"  {rule:<8} {d:>3d}  {cells}")

    print("\n  capacity = largest N at >= 0.90 recall")
    fits = {}
    for rule in ("hebbian", "delta"):
        for d in dims:
            row = table[(rule, d)]
            hit = [n for n, x in zip(lengths, row, strict=True) if x >= 0.90]
            cap = max(hit) if hit else 0
            censored = cap == max(lengths)
            fits[(rule, d)] = (cap, censored)
            tag = f"{cap}" + ("+" if censored else "")
            print(f"  {rule:<8} D={d:>3d}  N_max={tag:>6}")
        xs = np.array([np.log2(d) for d in dims], float)
        ys = np.array(
            [np.log2(max(1, fits[(rule, d)][0])) for d in dims], float
        )
        ok = np.array([fits[(rule, d)][0] > 0 for d in dims])
        if ok.sum() >= 2:
            slope, intercept = np.polyfit(xs[ok], ys[ok], 1)
            print(
                f"  fit      {rule}: log2(N_max) = {slope:.2f} log2(D) + "
                f"{intercept:.2f}  (capacity ~ D^{slope:.2f})"
            )
    return table, fits


# ---------------------------------------------------------------------------
# B. bounded exact register
# ---------------------------------------------------------------------------


def register_curve(
    d=64,
    length=256,
    register=32,
    trials=8,
    buckets=((0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)),
) -> list[tuple[str, list[float]]]:
    """Verbatim recall by distance from the end of the stream.

    Bucket (lo, hi) means positions whose distance from the end is in [lo, hi):
    (0, 8) is the last eight tokens, (128, 256) is the oldest half. State-only
    read is compared with a read that first checks an exact register of the last
    `register` tokens, then falls back to the state.
    """
    rng = np.random.default_rng(SEED + 1)
    vocab = d  # square state: d x d, same accounting as the shipped heads
    eye = np.eye(vocab)
    recent = length - register
    out = []
    for name in ("state only", f"state + register({register})"):
        rows = []
        for lo, hi in buckets:
            acc = 0.0
            for _ in range(trials):
                k = unit(rng.standard_normal((length, d)))
                lab = rng.integers(0, vocab, length)
                s = hebbian_state(k, eye[lab])
                idx = np.arange(max(0, length - hi), length - lo)
                pred = (k[idx] @ s.T).argmax(1)
                if name != "state only":
                    hit = idx >= recent
                    pred[hit] = lab[idx[hit]]
                acc += float((pred == lab[idx]).mean())
            rows.append(acc / trials)
        out.append((name, rows))
    return out


def shipped_width(trials=4) -> None:
    """The long-doc package is 4 layers x 7 heads of a 64 x 64 state.

    Capacity per head is measured at d=64; the shipped state is 28 of those.
    """
    rng = np.random.default_rng(SEED + 2)
    print("\nC. the shipped long-doc state: 28 heads of d=64 (448 KB total)")
    ns = (64, 128, 256, 512)
    print("  rule     head d=64  " + "".join(f"{n:>7d}" for n in ns))
    caps = {}
    for rule in ("hebbian", "delta"):
        row = [recall_at(rule, 64, n, trials, rng) for n in ns]
        print(f"  {rule:<11}" + " " * 9 + "".join(f"{x:>7.2f}" for x in row))
        caps[rule] = max(
            [n for n, x in zip(ns, row, strict=True) if x >= 0.90], default=0
        )
    heads, layers = 7, 4
    for rule, cap in caps.items():
        print(
            f"  {rule}: ~{cap} facts/head at 0.90  ->  "
            f"{layers * heads} heads ~= {layers * heads * cap:,} facts "
            f"across the full state"
        )
    print("  (Independent heads assumed; upper bound, not a measured model.)")


def main() -> None:
    frontier()
    print("\nB. verbatim recall by distance from the end (d=64, L=256)")
    curves = register_curve()
    buckets = ["0-7", "8-15", "16-31", "32-63", "64-127", "128-255"]
    print("  arm                 " + "".join(f"{b:>8}" for b in buckets))
    for name, rows in curves:
        print(f"  {name:<20}" + "".join(f"{x:>8.2f}" for x in rows))
    print("\n  The register is exact inside its window by construction; the")
    print("  measurement shows what the state alone can actually copy, and")
    print("  therefore how large a register has to be to close the gap.")
    shipped_width()
    print("DONE")


if __name__ == "__main__":
    main()
