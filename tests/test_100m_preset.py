"""Smoke tests for the ~100M-parameter equal-FLOPs preset.

The preset is a config-only addition (no new code path), so the test checks
that both arms are ~100M, matched in width/depth, cover the 1M length, and
that the linear arm builds and runs a tiny forward on CPU.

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

from longdoc_qa import PRESETS, est_params, vocab_size  # noqa: E402
from t4_experiment import LM  # noqa: E402


class Test100MPreset(unittest.TestCase):
    def test_preset_shape_and_parameter_budget(self) -> None:
        p = PRESETS["100m"]
        self.assertIn("palimpsest100", p["arms"])
        self.assertIn("dense100", p["arms"])
        vocab = vocab_size(p["K"], p["FV"])
        params = {a: est_params({**c, "K": p["K"], "FV": p["FV"]}, vocab)
                  for a, c in p["arms"].items()}
        for name, n in params.items():
            self.assertGreater(n, 90_000_000, f"{name} is too small: {n:,}")
            self.assertLess(n, 105_000_000, f"{name} is too large: {n:,}")
        self.assertEqual(params["palimpsest100"], params["dense100"])
        lin, den = p["arms"]["palimpsest100"], p["arms"]["dense100"]
        for key in ("d", "h", "layers", "dff"):
            self.assertEqual(lin[key], den[key])
        self.assertEqual(p["lens"][-1], 1_048_576)
        self.assertEqual(p["arms"]["palimpsest100"]["kind"], "linear")
        self.assertEqual(p["arms"]["dense100"]["kind"], "softmax")

    def test_linear_arm_builds_and_runs_a_tiny_forward(self) -> None:
        p = PRESETS["100m"]
        c = {**p["arms"]["palimpsest100"], "K": p["K"], "FV": p["FV"]}
        vocab = vocab_size(p["K"], p["FV"])
        torch.manual_seed(0)
        model = LM(vocab, c["d"], c["h"], c["layers"], c["dff"], "linear",
                   max_T=16, chunk=p["chunk"], use_pos=False)
        n = sum(q.numel() for q in model.parameters())
        self.assertGreater(n, 90_000_000)
        x = torch.randint(0, vocab, (1, 4))
        with torch.no_grad():
            logits = model(x)
        self.assertEqual(tuple(logits.shape), (1, 4, vocab))
        del model


if __name__ == "__main__":
    unittest.main()
