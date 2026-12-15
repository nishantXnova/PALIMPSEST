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


class TestSharedStraightThroughSelector(unittest.TestCase):
    """The CPU-winning joint recipe: one shared gate + hard STE forward.

    Both pieces matter.  A per-head selector can satisfy the joint objective by
    writing a fact on only some heads, which looks fine at short training
    filler and starves the read at long range.  A soft train gate / hard deploy
    gate also differs on the boundary tokens, so a gate can write "enough" in
    training and still round to zero at deployment.  These tests pin the two
    mechanics behind the 119K CPU 3-seed recipe.
    """

    def _model(self, bias, shared=False, ste=False):
        torch.manual_seed(0)
        model = LM(vocab=72, d=32, h=4, n_layer=1, dff=64, kind="linear",
                   max_T=128, chunk=16, use_pos=False,
                   selector_shared=shared)
        with torch.no_grad():
            model.wn.weight.zero_()
            model.wn.bias.fill_(bias)
        model.selector_ste = ste
        return model

    def test_shared_selector_has_one_logit_for_all_heads(self) -> None:
        model = self._model(3.0, shared=True)
        self.assertEqual(model.wn.out_features, 1)
        h = torch.randn(2, 5, 32)
        sel = model._selector(h)
        self.assertEqual(tuple(sel.shape), (2, 5, 1))
        model.selector_ste = True
        h = h.clone().requires_grad_(True)
        model._selector(h).sum().backward()
        self.assertGreater(model.wn.bias.grad.abs().sum().item(), 0.0)

    def test_default_selector_is_per_head(self) -> None:
        model = self._model(3.0)
        self.assertEqual(model.wn.out_features, 4)
        self.assertEqual(tuple(model._selector(torch.randn(2, 5, 32)).shape),
                         (2, 5, 4))

    def test_ste_forward_is_hard_and_gradient_is_identity(self) -> None:
        h = torch.randn(2, 5, 32)
        # Closed gate: forward is exactly 0, but the straight-through gradient
        # still reaches the logits (a comparison alone would kill it).
        model = self._model(-3.0, shared=True, ste=True)
        sel = model._selector(h)
        self.assertEqual(float(sel.detach().abs().max()), 0.0)
        (sel * torch.randn_like(sel)).sum().backward()
        self.assertGreater(model.wn.bias.grad.abs().sum().item(), 0.0)

        # Open gate: forward is exactly 1.
        model = self._model(3.0, shared=True, ste=True)
        sel = model._selector(h)
        self.assertEqual(float(sel.detach().min()), 1.0)

    def test_ste_deploy_hard_mask_matches_training_forward(self) -> None:
        torch.manual_seed(1)
        h = torch.randn(2, 5, 32)
        model = self._model(0.0, shared=True, ste=True)
        with torch.no_grad():
            model.wn.weight.normal_()
            model.wn.bias.fill_(0.1)
        train_sel = model._selector(h).detach().clone()
        model.hard_selector = True
        deploy_sel = model._selector(h).detach().clone()
        self.assertEqual(train_sel.tolist(), deploy_sel.tolist())
        # And the gate is genuinely mixed on random rows, so this is not
        # comparing all-zero or all-one tensors.
        self.assertGreater(float(train_sel.mean()), 0.0)
        self.assertLess(float(train_sel.mean()), 1.0)

    def test_ste_full_forward_reaches_the_shared_selector(self) -> None:
        gen = torch.Generator().manual_seed(0)
        x, y, mask = make_train_batch(4, 8, 16, 2, 32, 8, gen, "cpu")
        model = self._model(3.0, shared=True, ste=True)
        logits = model(x, head_mask=mask)
        loss = F.cross_entropy(logits, y[mask])
        loss.backward()
        self.assertIsNotNone(model.wn.bias.grad)
        self.assertGreater(model.wn.bias.grad.abs().sum().item(), 0.0)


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
