"""The hybrid read: window + register + state in one bounded memory.

A dense transformer keeps a key and a value for every token, forever. The
proposal here is three memories with three different jobs:

  window    exact, positional, last W tokens       -- copy, syntax, local
  register  exact, content-addressed, R slots      -- instructions, facts
  state     compressed, constant, all history      -- the long tail

A read checks the window (if it is asking about a recent position), then the
register (if it recognises the key), then falls back to the state. Each layer
answers only where it is exact or useful, and defers otherwise.

This is the read-side contract, not a trained LM: it measures what the
composition can do before any gradients. Training the gates is the next step.

Run:  python hybrid_layer.py
"""

from __future__ import annotations

import numpy as np

from register import Register, unit


class HybridMemory:
    """Bounded memory with exact local reads and a compressed global fallback."""

    def __init__(
        self,
        d: int,
        dv: int,
        window: int = 32,
        slots: int = 16,
        policy: str = "lfu",
    ):
        self.d, self.dv = d, dv
        self.window = window
        self.reg = Register(slots, d, dv, policy) if slots else None
        self.s = np.zeros((dv, d))
        self.t = 0
        self.recent: list[tuple[int, np.ndarray]] = []  # (position, value)

    def write(self, k: np.ndarray, v: np.ndarray) -> None:
        self.t += 1
        self.s += np.outer(v, k)
        if self.reg is not None:
            self.reg.write(k, v)
        self.recent.append((self.t - 1, v))
        if len(self.recent) > self.window:
            self.recent.pop(0)

    def read(self, q: np.ndarray, pos: int | None = None):
        """Return (value, source) where source is window/register/state."""
        if pos is not None:
            for p, v in reversed(self.recent):
                if p == pos:
                    return v, "window"
        if self.reg is not None:
            v, _ = self.reg.read(q)
            if v is not None:
                return v, "register"
        return self.s @ q, "state"


# ---------------------------------------------------------------------------
# demo 1: verbatim copy, by distance from the end
# ---------------------------------------------------------------------------


def copy_demo(
    length: int = 512,
    d: int = 64,
    window: int = 32,
    slots: int = 16,
    trials: int = 4,
    buckets=((0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 512)),
):
    rng = np.random.default_rng(3)
    eye = np.eye(32)
    print(
        f"copy: L={length}  d={d}  window={window}  register={slots}  "
        f"{trials} streams"
    )
    print("  arm                 " + "".join(f"{f'{a}-{b - 1}':>9}" for a, b in buckets))
    rows = {"state": [], "window": [], "hybrid": []}
    for lo, hi in buckets:
        hit = {"state": 0.0, "window": 0.0, "hybrid": 0.0}
        total = 0
        for _ in range(trials):
            k = unit(rng.standard_normal((length, d)))
            lab = rng.integers(0, 32, length)
            mem = HybridMemory(d, 32, window=window, slots=slots)
            for t in range(length):
                mem.write(k[t], eye[lab[t]])
            for t in range(max(0, length - hi), length - lo):
                q = k[t]
                s_pred = int(np.argmax(mem.s @ q))
                w_pred = None
                for p, v in mem.recent:
                    if p == t:
                        w_pred = int(np.argmax(v))
                h_val, source = mem.read(q, t)
                h_pred = int(np.argmax(h_val))
                hit["state"] += int(s_pred == lab[t])
                hit["window"] += int(w_pred == lab[t])
                hit["hybrid"] += int(h_pred == lab[t])
                total += 1
        for name in rows:
            rows[name].append(hit[name] / total)
    for name, vals in rows.items():
        print(f"  {name:<20}" + "".join(f"{x:>9.2f}" for x in vals))
    return rows


# ---------------------------------------------------------------------------
# demo 2: many facts, recent vs old
# ---------------------------------------------------------------------------


def facts_demo(
    n_facts: int = 512,
    d: int = 64,
    slots: int = 16,
    window: int = 16,
    trials: int = 6,
):
    rng = np.random.default_rng(4)
    eye = np.eye(64)
    print(
        f"\nfacts: {n_facts} keys  d={d}  window={window}  register={slots}  "
        f"{trials} streams"
    )
    print("  query set        state   window  register  hybrid")
    for label, recent in (("recent 16", True), ("old   16", False)):
        acc = {"state": 0.0, "window": 0.0, "register": 0.0, "hybrid": 0.0}
        total = 0
        for _ in range(trials):
            k = unit(rng.standard_normal((n_facts, d)))
            lab = rng.integers(0, 64, n_facts)
            mem = HybridMemory(d, 64, window=window, slots=slots)
            for t in range(n_facts):
                mem.write(k[t], eye[lab[t]])
            idx = range(n_facts - 16, n_facts) if recent else range(16)
            for t in idx:
                q = k[t]
                s_pred = int(np.argmax(mem.s @ q))
                w_pred = None
                for p, v in mem.recent:
                    if p == t:
                        w_pred = int(np.argmax(v))
                r_val = None
                if mem.reg is not None:
                    r_val, _ = mem.reg.read(q)
                h_val, _ = mem.read(q, t)
                acc["state"] += int(s_pred == lab[t])
                acc["window"] += int(w_pred == lab[t])
                acc["register"] += int(r_val is not None and np.argmax(r_val) == lab[t])
                acc["hybrid"] += int(np.argmax(h_val) == lab[t])
                total += 1
        print(
            f"  {label:<14}  " + "".join(f"{acc[n] / total:>7.2f}  " for n in
                                         ("state", "window", "register", "hybrid"))
        )
    print(
        "\n  Window is exact only for the last `window` positions; register is"
        "\n  exact only for resident keys; the state is lossy everywhere."
        "\n  The hybrid is near 1.0 wherever any exact memory covers the query."
    )


if __name__ == "__main__":
    copy_demo()
    facts_demo()
