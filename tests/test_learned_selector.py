"""Tests for the learned write selector.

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

from learned_selector import (  # noqa: E402
    GatedRecall,
    make_recall_batch,
    value_mask,
)


class TestRecallTask(unittest.TestCase):
    def test_batch_shape_and_query_target(self) -> None:
        gen = torch.Generator().manual_seed(0)
        B, N, K = 8, 5, 16
        x, y = make_recall_batch(gen, B, N, K, "cpu")
        self.assertEqual(x.shape, (B, 2 * N + 1))
        self.assertEqual(y.shape, (B, 2 * N + 1))
        keys = x[:, 0 : 2 * N : 2]
        vals = x[:, 1 : 2 * N : 2]
        for b in range(B):
            match = (keys[b] == x[b, -1]).nonzero().flatten()
            self.assertEqual(match.numel(), 1)
            self.assertEqual(int(y[b, -1]), int(vals[b, match[0]]))

    def test_value_mask(self) -> None:
        mask = value_mask(7, "cpu")
        self.assertEqual(mask.tolist(), [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])


class TestGatedRecall(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.V, self.d, self.T = 33, 8, 7
        self.x = torch.randint(0, self.V, (2, self.T))

    def _model(self, mode, kind="token"):
        return GatedRecall(self.V, self.d, mode=mode, gate_kind=kind)

    def test_all_modes_return_correct_shapes(self) -> None:
        for mode in ("learned", "oracle", "all", "none"):
            for kind in ("content", "token", "both"):
                model = self._model(mode, kind)
                out, b, S = model(self.x, return_gate=True)
                self.assertEqual(out.shape, (2, self.T, self.V))
                self.assertEqual(b.shape, (2, self.T))
                self.assertEqual(S.shape, (2, self.V, self.d))
                self.assertTrue(torch.all(b >= 0).item())
                self.assertTrue(torch.all(b <= 1).item())

    def test_fixed_gates_are_constant(self) -> None:
        _, ones, _ = self._model("all").forward(self.x, return_gate=True)
        _, zeros, _ = self._model("none").forward(self.x, return_gate=True)
        self.assertTrue(torch.all(ones == 1).item())
        self.assertTrue(torch.all(zeros == 0).item())

    def test_oracle_gate_is_the_value_mask(self) -> None:
        _, b, _ = self._model("oracle").forward(self.x, return_gate=True)
        expected = value_mask(self.T, "cpu").expand(2, -1)
        self.assertTrue(torch.equal(b, expected))

    def test_learned_gate_receives_gradient(self) -> None:
        model = self._model("learned", "token")
        out = model(self.x)
        out[:, -1].sum().backward()
        self.assertIsNotNone(model.token_gate.weight.grad)
        grad = model.token_gate.weight.grad
        self.assertTrue(torch.isfinite(grad).all().item())

    def test_content_gate_receives_gradient(self) -> None:
        model = self._model("learned", "content")
        out = model(self.x)
        out[:, -1].sum().backward()
        grads = [p.grad for p in model.content_gate.parameters()]
        self.assertTrue(all(g is not None for g in grads))
        self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))

    def test_no_write_leaves_the_state_zero(self) -> None:
        model = self._model("none")
        _, _, S = model(self.x, return_gate=True)
        self.assertTrue(torch.all(S == 0).item())


if __name__ == "__main__":
    unittest.main()
