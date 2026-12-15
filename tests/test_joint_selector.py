"""Tests for the jointly trained token-role selector.

The frozen stage-2 fit is a weak learner on the task loss (see FINDINGS.md).
Joint training lets the model and the selector co-adapt; these tests pin the
two mechanics that makes that possible and the label-free threshold deploy:

  * the selector receives a real task-loss gradient at the joint init (bias 4,
    not the stage-2 bias 10 where sigmoid'(10) is 4.5e-5);
  * `selector_threshold` actually moves the hard deploy mask.

Run:  python -m pytest tests -q
"""

from __future__ import annotations

import os
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from longdoc_qa import make_train_batch  # noqa: E402
from t4_experiment import LM  # noqa: E402


class TestJointSelectorGradient(unittest.TestCase):
    def _model(self):
        torch.manual_seed(0)
        model = LM(vocab=72, d=32, h=4, n_layer=1, dff=64, kind="linear",
                   max_T=128, chunk=16, use_pos=False)
        # The joint init: near-open gate with a usable derivative.
        with torch.no_grad():
            model.wn.weight.zero_()
            model.wn.bias.fill_(4.0)
        return model

    def test_task_loss_reaches_the_selector(self) -> None:
        model = self._model()
        gen = torch.Generator().manual_seed(0)
        x, y, mask = make_train_batch(4, 8, 16, 2, 32, 8, gen, "cpu")
        logits = model(x, head_mask=mask)
        loss = F.cross_entropy(logits, y[mask])
        loss.backward()
        grad = model.wn.bias.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum().item(), 0.0,
                           "the joint selector got no task-loss gradient")

    def test_joint_init_is_not_saturated(self) -> None:
        model = self._model()
        h = torch.randn(2, 5, 32)
        sel = model._selector(h)
        # sigmoid(4) ~ 0.982: near open, unlike the stage-2 sigmoid(10).
        self.assertGreater(sel.min().item(), 0.9)
        self.assertLess(sel.max().item(), 1.0)
        sel.float().sum().backward()
        self.assertGreater(model.wn.weight.grad.abs().sum().item(), 0.0)


class TestSelectorThreshold(unittest.TestCase):
    def _model(self):
        torch.manual_seed(0)
        model = LM(vocab=64, d=32, h=4, n_layer=1, dff=64, kind="linear",
                   max_T=16, chunk=4, use_pos=False)
        with torch.no_grad():
            model.wn.weight.zero_()
            model.wn.bias.fill_(3.0)     # sigmoid(3) ~ 0.953
        model.hard_selector = True
        return model

    def test_threshold_controls_the_hard_mask(self) -> None:
        model = self._model()
        h = torch.randn(2, 5, 32)
        model.selector_threshold = 0.99
        self.assertEqual(float(model._selector(h).max()), 0.0)
        model.selector_threshold = 0.5
        self.assertEqual(float(model._selector(h).min()), 1.0)

    def test_default_threshold_matches_the_old_0_5(self) -> None:
        model = self._model()
        self.assertEqual(model.selector_threshold, 0.5)


if __name__ == "__main__":
    unittest.main()
