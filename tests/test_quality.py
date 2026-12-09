"""Quality gates: the model learns, and the state stays flat for a long stream.

Run:  python tests/test_quality.py
CPU-only, ~10 seconds.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from palimpsest_ai import PalimpsestConfig, PalimpsestForCausalLM  # noqa: E402
from palimpsest_ai.train import build_parser, train  # noqa: E402


def tiny_config(**overrides) -> PalimpsestConfig:
    base = dict(
        vocab_size=256,
        d_model=64,
        n_layer=1,
        n_head=4,
        d_ff=128,
        chunk_size=32,
        rule="hebbian",
        use_write_selector=True,
        use_position_embeddings=False,
    )
    base.update(overrides)
    return PalimpsestConfig(**base)


class TestLearning(unittest.TestCase):
    def test_learns_a_cycle(self):
        """A next-token task with a deterministic answer must be learned."""
        torch.manual_seed(1)
        raw = b"abcdefghijklmnopqrstuvwxyz " * 2000
        ids = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
        model = PalimpsestForCausalLM(tiny_config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

        def batch(n: int = 8, length: int = 64) -> torch.Tensor:
            starts = torch.randint(0, ids.numel() - length - 1, (n,))
            return torch.stack([ids[int(s) : int(s) + length] for s in starts])

        model.train()
        last = float("inf")
        for _ in range(120):
            x = batch()
            loss = model(x, labels=x).loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            last = loss.item()

        self.assertLess(last, 0.05)
        model.eval()
        with torch.no_grad():
            x = batch(16, 128)
            logits = model(x).logits
            accuracy = (logits[:, :-1].argmax(-1) == x[:, 1:]).float().mean().item()
            generated = model.generate(
                torch.tensor([list(b"abcdefghij")]),
                max_new_tokens=24,
                do_sample=False,
            )
        self.assertGreater(accuracy, 0.95)
        self.assertEqual(
            bytes(generated[0, 10:].tolist()),
            b"klmnopqrstuvwxyz abcdefg",
        )


class TestTrainCLI(unittest.TestCase):
    def test_short_run_saves_and_loads(self):
        text = "The house remembered every winter. " * 300
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "text.txt"
            data.write_text(text, encoding="utf-8")
            out = Path(tmp) / "run"
            args = build_parser().parse_args(
                [
                    "--data",
                    str(data),
                    "--preset",
                    "tiny",
                    "--seq-len",
                    "64",
                    "--batch-size",
                    "2",
                    "--steps",
                    "3",
                    "--eval-every",
                    "0",
                    "--eval-batches",
                    "1",
                    "--log-every",
                    "100",
                    "--chars",
                    "5000",
                    "--out",
                    str(out),
                ]
            )
            train(args)
            self.assertTrue((out / "config.json").exists())
            self.assertTrue((out / "model.pt").exists())
            model = PalimpsestForCausalLM.from_pretrained(str(out))
            x = torch.randint(0, 256, (1, 8))
            with torch.no_grad():
                self.assertTrue(torch.isfinite(model(x).logits).all())


class TestLongStream(unittest.TestCase):
    def test_state_is_flat_for_20k_tokens(self):
        torch.manual_seed(2)
        model = PalimpsestForCausalLM(tiny_config(chunk_size=128)).eval()
        state = model.init_state(1, torch.device("cpu"))
        expected = state.memory_bytes()
        logits = None
        with torch.no_grad():
            for _ in range(160):  # 160 x 128 = 20,480 tokens
                x = torch.randint(0, 256, (1, 128))
                logits, state = model.stream(x, state)
        self.assertEqual(state.memory_bytes(), expected)
        self.assertEqual(expected, model.state_bytes())
        self.assertTrue(torch.isfinite(logits).all())
        self.assertEqual(state.position_offset, 20_480)

    def test_truncated_bptt_detaches(self):
        torch.manual_seed(3)
        model = PalimpsestForCausalLM(tiny_config())
        model.train()
        state = model.init_state(1, torch.device("cpu"))
        logits, state = model.stream(torch.randint(0, 256, (1, 32)), state)
        logits.sum().backward()
        state.detach_()
        self.assertTrue(all(not t.requires_grad for pair in state.per_layer for t in pair))


if __name__ == "__main__":
    unittest.main(verbosity=2)
