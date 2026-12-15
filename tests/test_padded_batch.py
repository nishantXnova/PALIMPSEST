"""Padded batches must match per-sequence execution exactly.

A padded batch is exact for the linear arm once the write gate is zeroed on
pad positions: pads then contribute nothing to the carried state and cannot
reach an earlier query.  The dense arm's causal attention already ignores
trailing pads.  These tests pin `LM.forward_padded` and `forward_stream(...,
lengths=...)` to that guarantee.

Run:  python -m pytest tests -q
"""

from __future__ import annotations

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from t4_experiment import LM  # noqa: E402


def _model(kind: str) -> LM:
    torch.manual_seed(0)
    return LM(vocab=37, d=24, h=4, n_layer=2, dff=48, kind=kind,
              max_T=64, chunk=8, use_pos=False, rope=(kind == "softmax"))


class TestForwardPadded(unittest.TestCase):
    def test_padded_batch_matches_unpadded_rows(self) -> None:
        for kind in ("linear", "softmax"):
            model = _model(kind)
            lengths = torch.tensor([11, 5, 16])
            x = torch.randint(0, 37, (3, 16))
            padded = torch.zeros(3, 16, dtype=torch.long)
            for i, L in enumerate(lengths):
                padded[i, :int(L)] = x[i, :int(L)]
            with torch.no_grad():
                got = model.forward_padded(padded, lengths)
                ref = torch.stack([
                    model(x[i:i + 1, :int(L)])[0, -1]
                    for i, L in enumerate(lengths)
                ])
            self.assertEqual(tuple(got.shape), (3, 37))
            self.assertTrue(
                torch.allclose(got, ref, atol=1e-4),
                f"{kind}: padded batch differs from unpadded rows "
                f"(max diff {(got - ref).abs().max().item():.2e})")

    def test_padding_token_id_does_not_matter(self) -> None:
        # The pad rows are filled with real token ids, not a special pad id;
        # masking the write gate must make their values irrelevant.
        model = _model("linear")
        lengths = torch.tensor([7, 12])
        a = torch.zeros(2, 12, dtype=torch.long)
        b = torch.zeros(2, 12, dtype=torch.long)
        base = torch.randint(0, 37, (2, 12))
        a[:, :7] = b[:, :7] = base[:, :7]
        a[0, 7:] = 3
        b[0, 7:] = 29
        with torch.no_grad():
            oa = model.forward_padded(a, lengths)
            ob = model.forward_padded(b, lengths)
        self.assertTrue(torch.allclose(oa[0], ob[0], atol=1e-5))


class TestStreamingPadded(unittest.TestCase):
    def test_batched_stream_matches_each_row(self) -> None:
        model = _model("linear")
        model.eval()
        lengths = torch.tensor([10, 4])
        base = torch.randint(0, 37, (2, 10))
        padded = torch.zeros(2, 10, dtype=torch.long)
        for i, L in enumerate(lengths):
            padded[i, :int(L)] = base[i, :int(L)]
        query = torch.tensor([[3], [5]])
        with torch.no_grad():
            _, states = model.forward_stream(
                padded, None, lengths=lengths, return_logits=False)
            got, _ = model.forward_stream(
                query, states, last_only=True, return_logits=True)
            refs = []
            for i, L in enumerate(lengths):
                _, st = model.forward_stream(
                    base[i:i + 1, :int(L)], None, return_logits=False)
                out, _ = model.forward_stream(
                    query[i:i + 1], st, last_only=True, return_logits=True)
                refs.append(out[0, -1])
            ref = torch.stack(refs)
        self.assertTrue(
            torch.allclose(got[:, -1], ref, atol=1e-4),
            f"batched stream differs (max diff "
            f"{(got[:, -1] - ref).abs().max().item():.2e})")


if __name__ == "__main__":
    unittest.main()
