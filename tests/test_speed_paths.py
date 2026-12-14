"""Parity tests for the speed paths.

These guard the three changes that make the linear arm fast without changing
what it computes:

  * one fused QKV GEMM instead of three;
  * a per-token RMS-rescaled output projection that runs on fp16 tensor cores
    under AMP but keeps the exact fp32 gradient;
  * a state-only last layer during ingest, which skips a read that no one uses.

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

from chunked_linear_attn import ChunkedLinearAttn, _ScaledLinear  # noqa: E402
from t4_experiment import LM  # noqa: E402


class TestFusedProjection(unittest.TestCase):
    def test_fused_qkv_matches_unfused(self) -> None:
        torch.manual_seed(0)
        d, h, T = 32, 4, 9
        ref = ChunkedLinearAttn(d, h, chunk=4, fast=False).eval()
        fast = ChunkedLinearAttn(d, h, chunk=4, fast=True).eval()
        fast.load_state_dict(ref.state_dict())
        x = torch.randn(2, T, d)
        with torch.no_grad():
            a = ref(x)
            b = fast(x)
        self.assertTrue(
            torch.allclose(a, b, atol=1e-5, rtol=0),
            f"fused projection changed the output: {(a - b).abs().max():.2e}",
        )

    def test_fused_projection_gradients_reach_every_weight(self) -> None:
        torch.manual_seed(0)
        model = ChunkedLinearAttn(32, 4, chunk=4, fast=True)
        x = torch.randn(2, 9, 32)
        model(x).square().mean().backward()
        for name in ("wk", "wv", "wq", "o"):
            grad = getattr(model, name).weight.grad
            self.assertIsNotNone(grad, f"{name} got no gradient")
            self.assertTrue(torch.isfinite(grad).all(), f"{name} grad is not finite")


class TestScaledProjection(unittest.TestCase):
    def test_scaled_projection_tracks_fp32(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(32, 32)
        y = torch.randn(2, 5, 32)
        ref = F.linear(y, weight)
        got = _ScaledLinear.apply(y, weight)
        rel = (got - ref).abs().max() / ref.abs().max()
        # The function is deliberately an fp16 GEMM; 1e-3 relative is the
        # expected fp16 rounding, not drift.
        self.assertLess(rel.item(), 5e-3)

    def test_scaled_projection_survives_a_large_read(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(32, 32, requires_grad=True)
        y = torch.full((2, 5, 32), 1e6, requires_grad=True)
        raw = F.linear(y.detach().half(), weight.detach().half())
        self.assertFalse(torch.isfinite(raw).all(), "case is not extreme enough")
        out = _ScaledLinear.apply(y, weight)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertIsNotNone(weight.grad)
        self.assertTrue(torch.isfinite(weight.grad).all())

    def test_scaled_projection_gradient_matches_fp32(self) -> None:
        torch.manual_seed(0)
        weight = torch.randn(16, 16)
        y = torch.randn(2, 7, 16)
        ref_in = y.clone().requires_grad_(True)
        w_ref = weight.clone().requires_grad_(True)
        F.linear(ref_in, w_ref).square().sum().backward()

        fast_in = y.clone().requires_grad_(True)
        w_fast = weight.clone().requires_grad_(True)
        _ScaledLinear.apply(fast_in, w_fast).square().sum().backward()

        rel_in = (ref_in.grad - fast_in.grad).norm() / ref_in.grad.norm()
        rel_w = (w_ref.grad - w_fast.grad).norm() / w_ref.grad.norm()
        self.assertLess(rel_in.item(), 5e-3)
        self.assertLess(rel_w.item(), 5e-3)


class TestSelectorUnderAutocast(unittest.TestCase):
    """The token-role selector starts at bias=10, i.e. inside the fp16 flat
    spot of the sigmoid.  Under AMP the derivative `s(1-s)` underflows to zero
    and the selector silently stops learning; this was measured on a T4 as a
    gate pinned at 1.0 for 300 steps.  These tests keep that from coming back.
    """

    def _model(self):
        torch.manual_seed(0)
        return LM(vocab=64, d=32, h=4, n_layer=1, dff=64, kind="linear",
                  max_T=16, chunk=4, use_pos=False)

    def test_selector_gradient_survives_autocast(self) -> None:
        model = self._model()
        h = torch.randn(2, 5, 32)
        # CPU bf16 reproduces the same flat spot as CUDA fp16: sigmoid(10)
        # rounds to exactly 1.0, so the derivative is exactly 0.
        with torch.autocast("cpu", dtype=torch.bfloat16):
            sel = model._selector(h)
        # The forward value is still ~1, so stage-1 writes are unchanged.
        self.assertGreater(sel.min().item(), 0.999)
        sel.float().sum().backward()
        grad = model.wn.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum().item(), 0.0,
                           "selector received no gradient under autocast")

    def test_full_forward_reaches_the_selector_under_autocast(self) -> None:
        torch.manual_seed(0)
        model = self._model()
        x = torch.randint(0, 64, (2, 7))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(x)
        self.assertTrue(torch.isfinite(logits).all())
        logits.float().square().mean().backward()
        grad = model.wn.weight.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_hard_selector_is_exactly_one_at_init(self) -> None:
        model = self._model()
        model.hard_selector = True
        sel = model._selector(torch.randn(2, 5, 32))
        self.assertTrue(bool((sel == 1).all()))
        self.assertEqual(sel.dtype, torch.float32)


class TestStateOnlyIngest(unittest.TestCase):
    def _model(self):
        return LM(
            vocab=32, d=32, h=4, n_layer=3, dff=64, kind="linear",
            max_T=256, chunk=8, use_pos=False, rule="hebbian",
        ).eval()

    def test_state_only_matches_full_ingest(self) -> None:
        torch.manual_seed(0)
        model = self._model()
        x = torch.randint(0, 32, (2, 21))
        with torch.no_grad():
            _, full = model.forward_stream(
                x, None, return_logits=False, state_only=False)
            _, skip = model.forward_stream(
                x, None, return_logits=False, state_only=True)
        for (s_full, p_full), (s_skip, p_skip) in zip(full, skip, strict=True):
            self.assertTrue(torch.allclose(s_full, s_skip, atol=0, rtol=0))
            self.assertTrue(torch.allclose(p_full, p_skip, atol=0, rtol=0))

    def test_state_only_carries_across_calls(self) -> None:
        torch.manual_seed(0)
        model = self._model()
        x = torch.randint(0, 32, (2, 13))
        with torch.no_grad():
            _, st = model.forward_stream(
                x[:, :5], None, return_logits=False, state_only=True)
            _, split = model.forward_stream(
                x[:, 5:], st, return_logits=False, state_only=True)
            _, full = model.forward_stream(
                x, None, return_logits=False, state_only=True)
        for (a, pa), (b, pb) in zip(full, split, strict=True):
            self.assertTrue(torch.allclose(a, b, atol=1e-6))
            self.assertTrue(torch.allclose(pa, pb, atol=1e-6))

    def test_large_ingest_chunk_matches_small(self) -> None:
        torch.manual_seed(0)
        model = self._model()
        x = torch.randint(0, 32, (2, 37))
        with torch.no_grad():
            _, small = model.forward_stream(
                x, None, return_logits=False, state_only=True, chunk=8)
            _, big = model.forward_stream(
                x, None, return_logits=False, state_only=True, chunk=32)
        for (s_small, p_small), (s_big, p_big) in zip(
                small, big, strict=True):
            self.assertTrue(torch.allclose(
                s_small, s_big, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(
                p_small, p_big, atol=1e-6, rtol=1e-6))


class TestHeadMask(unittest.TestCase):
    def test_masked_head_matches_full_logits(self) -> None:
        torch.manual_seed(0)
        model = LM(
            vocab=32, d=32, h=4, n_layer=2, dff=64, kind="linear",
            max_T=64, chunk=8, use_pos=False, rule="hebbian",
        ).eval()
        x = torch.randint(0, 32, (2, 11))
        mask = torch.zeros(2, 11, dtype=torch.bool)
        mask[:, [3, 5, 9]] = True
        with torch.no_grad():
            full = model(x)
            selected = model(x, head_mask=mask)
        self.assertTrue(torch.allclose(full[mask], selected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
