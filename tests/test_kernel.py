"""Parity and gradient tests for the fused Triton delta kernel.

The kernel runs in Triton's CPU interpreter when no GPU is present, so these
tests are real checks on a CPU-only machine, not skips.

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

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

try:
    from chunked_delta_torch import chunk_delta
    from kernel_triton import HAS_TRITON, chunk_delta_triton

    IMPORT_ERROR = None
except ImportError as exc:  # pragma: no cover
    HAS_TRITON = False
    IMPORT_ERROR = exc


@unittest.skipUnless(HAS_TRITON, "Triton is not installed")
class TestTritonKernel(unittest.TestCase):
    def _inputs(self, n=2, t=37, d=16, heads=None):
        g = torch.Generator().manual_seed(0)
        streams = n * (heads or 1)
        q = torch.nn.functional.normalize(
            torch.randn(streams, t, d, generator=g), dim=-1
        )
        k = torch.nn.functional.normalize(
            torch.randn(streams, t, d, generator=g), dim=-1
        )
        v = torch.randn(streams, t, d, generator=g)
        a = torch.rand(streams, t, generator=g) * 0.1 + 0.9
        b = torch.rand(streams, t, generator=g) * 0.9 + 0.1
        if heads is not None:
            q = q.reshape(n, heads, t, d)
            k = k.reshape(n, heads, t, d)
            v = v.reshape(n, heads, t, d)
            a = a.reshape(n, heads, t)
            b = b.reshape(n, heads, t)
        return [x.contiguous() for x in (q, k, v, a, b)]

    def _check(self, n=2, t=37, d=16, c=16, heads=None):
        q, k, v, a, b = self._inputs(n, t, d, heads)
        ref = []
        for idx, x in enumerate((q, k, v, a, b)):
            if x.dim() == 4:
                ref.append(x.reshape(-1, x.shape[-2], x.shape[-1]))
            elif idx >= 3:
                ref.append(x.reshape(-1, x.shape[-1]))
            else:
                ref.append(x)
        out_ref, s_ref = chunk_delta(*ref, C=c)
        out, s = chunk_delta_triton(q, k, v, a, b, c=c)
        self.assertEqual(out.shape[-2:], out_ref.shape[-2:])
        self.assertEqual(s.shape, s_ref.shape)
        self.assertLess((out.reshape(out_ref.shape) - out_ref).abs().max().item(), 2e-4)
        self.assertLess((s - s_ref).abs().max().item(), 2e-4)

    def test_ragged_length(self):
        self._check(t=37)

    def test_power_of_two_length(self):
        self._check(t=64, d=32)

    def test_multi_head(self):
        self._check(n=2, t=33, d=16, heads=2)

    def test_gradient_flows(self):
        q, k, v, a, b = self._inputs(t=32)
        q.requires_grad_(True)
        out, _ = chunk_delta_triton(q, k, v, a, b, c=16)
        out.sum().backward()
        self.assertIsNotNone(q.grad)
        self.assertTrue(torch.isfinite(q.grad).all().item())

    def test_state_gradient_flows(self):
        q, k, v, a, b = self._inputs(t=32)
        k.requires_grad_(True)
        _, state = chunk_delta_triton(q, k, v, a, b, c=16)
        state.sum().backward()
        self.assertIsNotNone(k.grad)
        self.assertTrue(torch.isfinite(k.grad).all().item())

    def test_rejects_float16(self):
        q, k, v, a, b = self._inputs()
        with self.assertRaises(TypeError):
            chunk_delta_triton(
                q.half(), k.half(), v.half(), a.half(), b.half(), c=16
            )


if __name__ == "__main__":
    unittest.main()
