"""Data-integrity tests for the long-document QA task.

These do not train anything; they verify that the synthetic document is what
the experiment claims it is, so a silent label bug can never masquerade as a
null result.

    python test_longdoc_task.py
"""

import torch

from longdoc_qa import make_train_batch, make_eval_batch, fill_base


def _check_train(B=6, N=8, F=37, M=3, K=64, FV=8, seed=0):
    gen = torch.Generator().manual_seed(seed)
    device = "cpu"
    x, y, mask = make_train_batch(B, N, F, M, K, FV, gen, device)

    assert x.shape == y.shape == (B, 2 * N + F + 2 * M - 1), x.shape
    assert mask.shape == x.shape
    # Exactly M supervised predictions per document.
    assert int(mask.sum()) == B * M, mask.sum()

    keys = x[:, 0:2 * N:2]
    vals = x[:, 1:2 * N:2]
    # Pair section is key/value, key/value, ...
    assert keys.min() >= 0 and keys.max() < K
    assert vals.min() >= K and vals.max() < 2 * K

    # Filler (if any) lives in its own vocabulary range.
    if F:
        filler = x[:, 2 * N:2 * N + F]
        assert filler.min() >= 2 * K
        assert filler.max() < 2 * K + FV

    for b in range(B):
        positions = torch.nonzero(mask[b], as_tuple=False).squeeze(1).tolist()
        assert len(positions) == M
        for p in positions:
            qkey = x[b, p].item()
            qval = y[b, p].item()
            # The query key is a key token and the target a value token.
            assert qkey < K, (qkey, K)
            assert K <= qval < 2 * K, (qval, K)
            # The answer is exactly the value that followed that key earlier.
            matches = (keys[b] == qkey).nonzero(as_tuple=False).squeeze(1)
            assert len(matches) == 1, "keys must be unique within a document"
            assert vals[b, matches[0]].item() == qval, (qkey, qval)
    return True


def _check_kcur(B=8, N=32, F=40, M=4, K=64, FV=8, kk=8, seed=2):
    gen = torch.Generator().manual_seed(seed)
    device = "cpu"
    x, y, mask = make_train_batch(B, N, F, M, K, FV, gen, device, kk=kk)
    n = min(N, kk)
    assert x.shape == y.shape == (B, 2 * n + F + 2 * min(M, n) - 1), x.shape
    assert mask.shape == x.shape
    keys = x[:, 0:2 * n:2]
    vals = x[:, 1:2 * n:2]
    # The active key alphabet is exactly [0, kk), so early curriculum keys are
    # a strict subset of the model's full vocab.
    assert keys.min() >= 0 and keys.max() < kk, (keys.min(), keys.max(), kk)
    assert vals.min() >= K and vals.max() < 2 * K
    for b in range(B):
        assert len(set(keys[b].tolist())) == n, "keys must be unique per doc"
    # kk=K must reproduce the full-vocab batch exactly.
    g1 = torch.Generator().manual_seed(seed)
    g2 = torch.Generator().manual_seed(seed)
    a = make_train_batch(B, N, F, M, K, FV, g1, device, kk=K)
    b = make_train_batch(B, N, F, M, K, FV, g2, device)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    return True


def _check_eval(B=6, N=8, F=41, K=64, FV=8, seed=1):
    gen = torch.Generator().manual_seed(seed)
    device = "cpu"
    x, y = make_eval_batch(B, N, F, K, FV, gen, device)

    assert x.shape == (B, 2 * N + F + 1)
    assert y.shape == (B,)
    keys = x[:, 0:2 * N:2]
    vals = x[:, 1:2 * N:2]

    for b in range(B):
        qkey = x[b, -1].item()
        qval = y[b].item()
        assert qkey < K
        assert K <= qval < 2 * K
        matches = (keys[b] == qkey).nonzero(as_tuple=False).squeeze(1)
        assert len(matches) == 1
        assert vals[b, matches[0]].item() == qval
    return True


def main():
    cases = [
        dict(N=8, F=0),
        dict(N=8, F=37),
        dict(N=32, F=256),
        dict(N=32, F=255),   # odd filler flips the query parity
        dict(N=1, F=1, M=1),
    ]
    for c in cases:
        _check_train(**c)
        _check_eval(N=c["N"], F=c.get("F", 0))
        print(f"ok  N={c['N']:3d} F={c.get('F', 0):3d}")
    _check_kcur()
    print("ok  key-alphabet curriculum (kk clamps facts, kk=K is exact)")
    print("all long-doc task integrity checks passed")


if __name__ == "__main__":
    main()
