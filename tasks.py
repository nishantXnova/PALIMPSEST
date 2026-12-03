"""Two synthetic task families that separate the two walls.

The whole argument rests on the difference between:

  RECALL     -- fitting a fixed table of facts.  Capacity-bound.  Hitting a
                wall here is information theory (bits per parameter).
  REASONING  -- learning an algorithm and generalising to unseen inputs.
                Capability-bound.  Hitting a wall here is inductive bias /
                optimisation, not Shannon.

A fair "10M ~ 50M" claim must be judged on BOTH.  Win on recall and you beat
physics (you cheated); win on reasoning at equal compute and it is real.

Both tasks are next-token prediction over a shared 5-token layout, so one
model trains on both and the compute accounting is uniform.

Token layout (vocab = 4 + K):
    0 PAD | 1 ARROW '->' | 2 PLUS '+' | 3 EQ '=' | 4..4+K-1 SYMBOLS
"""

import numpy as np

PAD, ARROW, PLUS, EQ = 0, 1, 2, 3
SYM0 = 4
SEQ_LEN = 5


def vocab_size(K: int) -> int:
    return SYM0 + K


def _finish(tokens):
    """tokens: (n, 5) int -> (inp, tgt, mask) for the model.

    Model predicts tgt[i] from position i (i.e. tgt = tokens shifted by one).
    Only `score_idx` is scored; the rest of the mask is zero.
    """
    inp = tokens[:, :-1].copy()
    tgt = tokens[:, 1:].copy()
    mask = np.zeros_like(tgt)
    return inp, tgt, mask


class RecallTask:
    """Memorise F random (k1, k2) -> value associations."""

    score_idx = 2  # predict the value from the ARROW position

    def __init__(self, rng, K=16, n_facts=64):
        seen, facts = set(), []
        while len(facts) < n_facts:
            a, b = int(rng.integers(K)), int(rng.integers(K))
            if (a, b) in seen:
                continue
            seen.add((a, b))
            facts.append((a, b, int(rng.integers(K))))
        self.facts = np.array(facts, dtype=np.int64)
        self.K = K
        self._tokens = self._encode(self.facts)

    def _encode(self, facts):
        t = np.empty((len(facts), SEQ_LEN), dtype=np.int64)
        t[:, 0] = SYM0 + facts[:, 0]
        t[:, 1] = SYM0 + facts[:, 1]
        t[:, 2] = ARROW
        t[:, 3] = SYM0 + facts[:, 2]
        t[:, 4] = PAD
        return t

    def sample(self, rng, B):
        idx = rng.integers(0, len(self.facts), size=B)
        inp, tgt, mask = _finish(self._tokens[idx])
        mask[:, self.score_idx] = 1
        return inp, tgt, mask

    def all(self):
        inp, tgt, mask = _finish(self._tokens)
        mask[:, self.score_idx] = 1
        return inp, tgt, mask

    def __len__(self):
        return len(self.facts)


class ReasonTask:
    """Modular addition (a + b) mod M, with held-out pairs to test generalisation."""

    score_idx = 3  # predict the result from the EQ position

    def __init__(self, rng, M=7, holdout_frac=0.2):
        pairs = [(a, b) for a in range(M) for b in range(M)]
        rng.shuffle(pairs)
        n_hold = max(1, int(len(pairs) * holdout_frac))
        self.holdout = pairs[:n_hold]
        self.train = pairs[n_hold:]
        self.M = M
        self._train_tok = self._encode(self.train)
        self._hold_tok = self._encode(self.holdout)

    def _encode(self, pairs):
        t = np.empty((len(pairs), SEQ_LEN), dtype=np.int64)
        for i, (a, b) in enumerate(pairs):
            t[i] = (SYM0 + a, PLUS, SYM0 + b, EQ, SYM0 + ((a + b) % self.M))
        return t

    def sample(self, rng, B):
        idx = rng.integers(0, len(self.train), size=B)
        inp, tgt, mask = _finish(self._train_tok[idx])
        mask[:, self.score_idx] = 1
        return inp, tgt, mask

    def all_train(self):
        inp, tgt, mask = _finish(self._train_tok)
        mask[:, self.score_idx] = 1
        return inp, tgt, mask

    def all_holdout(self):
        inp, tgt, mask = _finish(self._hold_tok)
        mask[:, self.score_idx] = 1
        return inp, tgt, mask


def accuracy(model, data, score_idx, batch=128):
    """Exact-match accuracy at the task's scored position."""
    inp, tgt, _ = data
    correct = total = 0
    for s in range(0, len(inp), batch):
        logits, _ = model.forward(inp[s:s + batch])
        pred = logits[:, score_idx, :].argmax(axis=-1)
        gold = tgt[s:s + batch, score_idx]
        correct += int((pred == gold).sum())
        total += len(gold)
    return correct / max(1, total)
