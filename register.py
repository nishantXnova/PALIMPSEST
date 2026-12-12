"""A bounded exact register for a constant-memory model.

The state is a compressed summary. It has no recency, it is lossy, and after
many rewrites it accumulates stale values. Most agent and instruction tasks,
though, need a handful of tokens to be *exact*: the current instruction, the
latest tool result, the user's name. A bounded register gives those tokens an
exact home without growing a KV cache.

Three admission/eviction policies are implemented and measured:

  ring    -- evict the oldest write (pure recency)
  lfu     -- evict the slot with the fewest reads (protects hot keys)
  novelty -- never evict; only admit a key far from every resident slot

Reads are exact-match by cosine similarity with a deferral threshold. Below
it the register returns None and the caller falls back to the state. That
deferral is the hybrid contract: the register never guesses, so it cannot
poison an answer.

Run:  python register.py
"""

from __future__ import annotations

import numpy as np

from delta_rule_check import chunk_delta

MATCH = 0.95


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Register:
    """Bounded, content-addressed, exact memory with policy-based eviction."""

    def __init__(self, slots: int, d: int, dv: int, policy: str = "lfu"):
        if policy not in ("ring", "lfu", "novelty"):
            raise ValueError(policy)
        self.slots, self.d, self.dv = slots, d, dv
        self.policy = policy
        self.keys = np.zeros((slots, d))
        self.vals = np.zeros((slots, dv))
        self.valid = np.zeros(slots, bool)
        self.hits = np.zeros(slots, int)
        self.stamp = np.zeros(slots, int)
        self.clock = 0
        self.stats = {"insert": 0, "update": 0, "evict": 0, "skip": 0}

    def _best(self, q: np.ndarray) -> tuple[int, float]:
        if not self.valid.any():
            return -1, -1.0
        sims = self.keys @ q
        sims[~self.valid] = -1.0
        j = int(np.argmax(sims))
        return j, float(sims[j])

    def read(self, q: np.ndarray):
        """Return (value, score) on an exact-enough match, else (None, score)."""
        j, s = self._best(q)
        if j >= 0 and s >= MATCH:
            self.hits[j] += 1
            return self.vals[j].copy(), s
        return None, s

    def write(self, k: np.ndarray, v: np.ndarray) -> str:
        self.clock += 1
        j, s = self._best(k)
        if j >= 0 and s >= MATCH:
            self.vals[j] = v
            self.stamp[j] = self.clock
            self.stats["update"] += 1
            return "update"
        if not self.valid.all():
            j = int(np.argmin(self.valid))
            self.stats["insert"] += 1
        else:
            if self.policy == "novelty":
                self.stats["skip"] += 1
                return "skip"
            if self.policy == "ring":
                j = int(np.argmin(self.stamp))
            else:  # lfu: fewest hits, oldest stamp breaks ties
                j = int(np.lexsort((self.stamp, self.hits))[0])
            self.stats["evict"] += 1
        self.keys[j] = k
        self.vals[j] = v
        self.valid[j] = True
        self.hits[j] = 0
        self.stamp[j] = self.clock
        return "insert"

    def resident(self) -> np.ndarray:
        return self.valid.copy()


# ---------------------------------------------------------------------------
# the task: facts written, rewritten, and queried with skew
# ---------------------------------------------------------------------------


def zipf_probs(n: int, s: float = 1.2) -> np.ndarray:
    p = 1.0 / np.arange(1, n + 1) ** s
    return p / p.sum()


def stream_and_labels(
    rng: np.random.Generator,
    n: int = 256,
    d: int = 64,
    rounds: int = 8,
    per_round: int = 64,
):
    keys = unit(rng.standard_normal((n, d)))
    labels = rng.integers(0, n, n)
    writes = [(i, int(labels[i])) for i in range(n)]
    for _ in range(rounds):
        for i in rng.choice(n, per_round, replace=False):
            labels[i] = rng.integers(0, n)
            writes.append((int(i), int(labels[i])))
    return keys, labels.astype(int), writes


def state_matrix(keys: np.ndarray, writes, rule: str) -> np.ndarray:
    eye = np.eye(len(keys))
    if rule == "hebbian":
        s = np.zeros((len(keys), keys.shape[1]))
        for i, lab in writes:
            s += np.outer(eye[lab], keys[i])
        return s
    k = np.stack([keys[i] for i, _ in writes])
    v = np.stack([eye[lab] for _, lab in writes])
    _, s = chunk_delta(k, k, v, np.ones(len(k)), np.ones(len(k)), C=32)
    return s


def run(
    rule: str = "delta",
    policy: str = "lfu",
    slots: int = 32,
    dist: str = "zipf",
    n: int = 256,
    d: int = 64,
    rounds: int = 8,
    per_round: int = 64,
    queries_per_round: int = 128,
    final_queries: int = 2000,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    keys, labels, writes = stream_and_labels(rng, n, d, rounds, per_round)
    reg = Register(slots, d, n, policy) if slots else None
    eye = np.eye(n)
    probs = zipf_probs(n) if dist == "zipf" else None
    # Decouple popularity from write order: the hot keys are a random subset,
    # not the first ones written, so no policy gets a free win.
    order = rng.permutation(n)

    def sample(k: int) -> np.ndarray:
        if probs is None:
            return rng.integers(0, n, k)
        return order[rng.choice(n, k, p=probs)]

    # Interleave writes and reads so an LFU policy actually sees traffic.
    w = 0
    for _ in range(rounds + 1):
        upto = n + (_ + 1) * per_round if _ < rounds else len(writes)
        while w < min(upto, len(writes)):
            i, lab = writes[w]
            if reg is not None:
                reg.write(keys[i], eye[lab])
            w += 1
        if reg is not None:
            for i in sample(queries_per_round):
                reg.read(keys[i])

    s = state_matrix(keys, writes, rule)
    q = sample(final_queries)
    reg_acc = state_acc = hybrid = hits = 0
    for i in q:
        pred_v, score = reg.read(keys[i]) if reg is not None else (None, -1.0)
        if pred_v is not None:
            hits += 1
            ok_reg = int(np.argmax(pred_v) == labels[i])
            reg_acc += ok_reg
            hybrid += ok_reg
        else:
            ok_state = int(np.argmax(s @ keys[i]) == labels[i])
            state_acc += ok_state
            hybrid += ok_state
    misses = final_queries - hits
    return {
        "hit": hits / final_queries,
        "reg_acc": reg_acc / max(1, hits),
        "state_acc": state_acc / max(1, misses),
        "hybrid": hybrid / final_queries,
        "stats": reg.stats if reg else {},
    }


def baseline(rule: str, dist: str, **kw) -> float:
    """State-only accuracy, for the no-register row."""
    r = run(rule=rule, slots=0, dist=dist, **kw)
    return r["hybrid"]


def main() -> None:
    n, d, slots = 256, 64, 32
    print(
        f"facts={n}  d={d}  rewrites=8x64  register={slots} slots "
        f"({slots / n:.0%} of the table)"
    )
    for dist in ("zipf", "uniform"):
        print(f"\n  queries: {dist}")
        print("  arm                    hit%   reg-acc  state-acc  hybrid")
        for rule in ("hebbian", "delta"):
            base = baseline(rule, dist)
            print(
                f"  {rule + ' + no register':<22} {'-':>6}  {'-':>8}  "
                f"{base:>9.2f}  {base:>6.2f}"
            )
            for policy in ("ring", "lfu", "novelty"):
                r = run(rule=rule, policy=policy, slots=slots, dist=dist)
                print(
                    f"  {rule + ' + ' + policy:<22} {r['hit']:>6.0%}  "
                    f"{r['reg_acc']:>8.2f}  {r['state_acc']:>9.2f}  "
                    f"{r['hybrid']:>6.2f}"
                )

    print("\n  Policy detail under Zipf traffic (delta state):")
    for policy in ("ring", "lfu", "novelty"):
        r = run(rule="delta", policy=policy, slots=slots, dist="zipf")
        print(f"  {policy:<9} {r['stats']}")

    print(
        "\n  Reading: the register is exact inside the slots it holds, so its"
        "\n  accuracy is 1.00 by construction and the interesting number is"
        "\n  the hit rate. Under skewed traffic LFU keeps the hot keys and"
        "\n  beats a ring; under uniform traffic no policy can beat slots/n."
    )


if __name__ == "__main__":
    main()
