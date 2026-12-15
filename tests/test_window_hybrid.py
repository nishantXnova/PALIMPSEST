"""Exact local-window hybrid: full == streamed, and padded == unpadded.

`window > 0` adds causal softmax attention over the last W tokens to the
Heaviside state read on the chunked Hebbian arm, with zero new parameters
(the same q/k/v projections).  These tests pin the two contracts that make it
a drop-in:

* full-sequence and chunked streaming forward produce the same logits;
* a state-only ingest of a prefix followed by a query matches the full
  prefix+query forward at the query positions, including the window carried
  in the state;
* a right-padded batch stream matches each unpadded row even when trailing
  pads sit inside the window.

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


def _model(window: int, chunk: int = 8) -> LM:
    torch.manual_seed(0)
    return LM(vocab=37, d=24, h=4, n_layer=2, dff=48, kind="linear",
              max_T=64, chunk=chunk, use_pos=False, window=window)


class TestWindowHybrid(unittest.TestCase):
    def test_full_matches_streamed_with_small_and_large_chunks(self) -> None:
        model = _model(window=5, chunk=8)
        model.eval()
        x = torch.randint(0, 37, (2, 29))
        with torch.no_grad():
            ref = model(x)
            for chunk in (3, 17):
                got, _ = model.forward_stream(x, None, last_only=False,
                                              return_logits=True, chunk=chunk)
                self.assertTrue(
                    torch.allclose(got, ref, atol=1e-4),
                    f"chunk={chunk}: max diff "
                    f"{(got - ref).abs().max().item():.2e}")

    def test_window_is_active_and_no_new_parameters(self) -> None:
        base = _model(window=0, chunk=8)
        hyb = _model(window=5, chunk=8)
        # Same seed, same shapes: the window adds no parameters at all.
        sb = {k: v for k, v in base.state_dict().items()}
        sh = {k: v for k, v in hyb.state_dict().items()}
        self.assertEqual(set(sb), set(sh))
        for k in sb:
            self.assertEqual(tuple(sb[k].shape), tuple(sh[k].shape))
        x = torch.randint(0, 37, (1, 12))
        base.eval()
        hyb.eval()
        with torch.no_grad():
            a, b = base(x), hyb(x)
        self.assertGreater((a - b).abs().max().item(), 1e-4)

    def test_state_only_ingest_carries_window_to_query(self) -> None:
        model = _model(window=5, chunk=8)
        model.eval()
        prefix = torch.randint(0, 37, (2, 23))
        query = torch.randint(0, 37, (2, 4))
        full = torch.cat([prefix, query], dim=1)
        with torch.no_grad():
            ref = model(full)[:, -4:]
            _, states = model.forward_stream(
                prefix, None, return_logits=False, state_only=True, chunk=8)
            got, _ = model.forward_stream(
                query, states, last_only=True, return_logits=True, chunk=8)
        self.assertTrue(
            torch.allclose(got, ref, atol=1e-4),
            f"ingest->query differs (max diff "
            f"{(got - ref).abs().max().item():.2e})")

    def test_padded_stream_with_window_matches_rows(self) -> None:
        # Length 3 is shorter than the window, so its valid tokens sit before
        # trailing pads in the physical buffer; rolling must keep them.
        model = _model(window=4, chunk=8)
        model.eval()
        lengths = torch.tensor([10, 3])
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
            f"padded hybrid stream differs (max diff "
            f"{(got[:, -1] - ref).abs().max().item():.2e})")

    def test_forward_padded_with_window_matches_rows(self) -> None:
        model = _model(window=4, chunk=8)
        model.eval()
        lengths = torch.tensor([9, 3, 12])
        base = torch.randint(0, 37, (3, 12))
        padded = torch.zeros(3, 12, dtype=torch.long)
        for i, L in enumerate(lengths):
            padded[i, :int(L)] = base[i, :int(L)]
        with torch.no_grad():
            got = model.forward_padded(padded, lengths)
            ref = torch.stack([
                model(base[i:i + 1, :int(L)])[0, -1]
                for i, L in enumerate(lengths)
            ])
        self.assertTrue(
            torch.allclose(got, ref, atol=1e-4),
            f"forward_padded hybrid differs (max diff "
            f"{(got - ref).abs().max().item():.2e})")

    def test_window_rejects_non_hebbian_arms(self) -> None:
        with self.assertRaises(ValueError):
            LM(vocab=37, d=24, h=4, n_layer=1, dff=48, kind="softmax",
               max_T=64, chunk=8, use_pos=False, window=4)
        with self.assertRaises(ValueError):
            LM(vocab=37, d=24, h=4, n_layer=1, dff=48, kind="linear",
               max_T=64, chunk=8, use_pos=False, rule="delta", window=4)


if __name__ == "__main__":
    unittest.main()
