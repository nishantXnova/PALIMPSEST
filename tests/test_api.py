"""Correctness and usability tests for the public Palimpsest API.

Run:  python tests/test_api.py
No GPU, no network, no datasets needed.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from palimpsest_ai import (  # noqa: E402
    ByteTokenizer,
    PalimpsestConfig,
    PalimpsestForCausalLM,
    chunk_delta,
    scan_delta,
)


def tiny_config(**overrides) -> PalimpsestConfig:
    base = dict(
        vocab_size=256,
        d_model=64,
        n_layer=2,
        n_head=4,
        d_ff=128,
        chunk_size=16,
        rule="hebbian",
        use_write_selector=True,
        use_position_embeddings=False,
        tie_word_embeddings=False,
    )
    base.update(overrides)
    return PalimpsestConfig(**base)


class TestConfig(unittest.TestCase):
    def test_roundtrip(self):
        cfg = tiny_config()
        with tempfile.TemporaryDirectory() as d:
            cfg.save_pretrained(d)
            loaded = PalimpsestConfig.from_pretrained(d)
        self.assertEqual(cfg.to_dict(), loaded.to_dict())

    def test_rejects_bad_head_split(self):
        with self.assertRaises(ValueError):
            PalimpsestConfig(d_model=65, n_head=4)


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = tiny_config()
        self.model = PalimpsestForCausalLM(self.cfg)
        self.model.eval()

    def test_forward_shapes_and_loss(self):
        x = torch.randint(0, 256, (2, 24))
        out = self.model(x, labels=x)
        self.assertEqual(out.logits.shape, (2, 24, 256))
        self.assertIsNotNone(out.loss)
        self.assertTrue(torch.isfinite(out.loss))
        self.assertGreater(out.loss.item(), 0.0)

    def test_causal(self):
        x = torch.randint(0, 256, (1, 24))
        x2 = x.clone()
        x2[0, 12] = (x2[0, 12] + 1) % 256
        with torch.no_grad():
            a = self.model(x).logits
            b = self.model(x2).logits
        self.assertTrue(torch.allclose(a[:, :12], b[:, :12], atol=1e-6))
        self.assertFalse(torch.allclose(a[:, 12:], b[:, 12:], atol=1e-6))

    def test_stream_matches_full(self):
        x = torch.randint(0, 256, (1, 37))
        with torch.no_grad():
            full = self.model(x).logits
            logits, state = self.model.stream(x[:, :16], None)
            logits2, state = self.model.stream(x[:, 16:32], state)
            logits3, state = self.model.stream(x[:, 32:], state)
            streamed = torch.cat([logits, logits2, logits3], dim=1)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5))

    def _stream_rule(self, rule: str, chunks=(13, 24, 3), seed=7):
        torch.manual_seed(seed)
        model = PalimpsestForCausalLM(tiny_config(rule=rule)).eval()
        x = torch.randint(0, 256, (1, sum(chunks)))
        with torch.no_grad():
            full = model(x).logits
            pieces, state = [], None
            start = 0
            for n in chunks:
                logits, state = model.stream(x[:, start : start + n], state)
                pieces.append(logits)
                start += n
            streamed = torch.cat(pieces, dim=1)
            # The carried (S, prev) must equal a full scan of the same tokens.
            full_state = model.init_state(1, torch.device("cpu"))
            _, full_state = model.model.stream(x, full_state)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5))
        self.assertEqual(state.memory_bytes(), model.state_bytes())
        self.assertEqual(state.position_offset, sum(chunks))
        for carried, scanned in zip(state.per_layer, full_state.per_layer, strict=True):
            for a, b in zip(carried, scanned, strict=True):
                self.assertTrue(torch.allclose(a, b, atol=1e-5))
        return model, x

    def test_delta_stream_matches_full(self):
        model, x = self._stream_rule("delta")
        with torch.no_grad():
            streamed = model.generate(x[:, :8], max_new_tokens=5, do_sample=False)
            out = x[:, :8]
            for _ in range(5):
                nxt = model(out).logits[:, -1, :].argmax(-1, keepdim=True)
                out = torch.cat([out, nxt], dim=1)
        self.assertTrue(torch.equal(streamed, out))

    def test_gated_delta_stream_matches_full(self):
        model, x = self._stream_rule("gated-delta")
        with torch.no_grad():
            streamed = model.generate(x[:, :8], max_new_tokens=5, do_sample=False)
            out = x[:, :8]
            for _ in range(5):
                nxt = model(out).logits[:, -1, :].argmax(-1, keepdim=True)
                out = torch.cat([out, nxt], dim=1)
        self.assertTrue(torch.equal(streamed, out))

    def test_state_memory_constant(self):
        with torch.no_grad():
            _, s3 = self.model.stream(torch.randint(0, 256, (1, 3)), None)
            _, s30 = self.model.stream(torch.randint(0, 256, (1, 30)), None)
        expected = (
            self.cfg.n_layer * self.cfg.n_head * (self.cfg.head_dim**2 + self.cfg.head_dim) * 4
        )
        self.assertEqual(s3.memory_bytes(), expected)
        self.assertEqual(s30.memory_bytes(), expected)
        self.assertEqual(self.model.state_bytes(), expected)

    def test_save_load_roundtrip(self):
        x = torch.randint(0, 256, (1, 12))
        with tempfile.TemporaryDirectory() as d:
            self.model.save_pretrained(d)
            loaded = PalimpsestForCausalLM.from_pretrained(d)
            loaded_bf16 = PalimpsestForCausalLM.from_pretrained(d, dtype=torch.bfloat16)
        with torch.no_grad():
            a = self.model(x).logits
            b = loaded(x).logits
            c = loaded_bf16(x).logits
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertEqual(loaded_bf16.dtype, torch.bfloat16)
        self.assertEqual(c.dtype, torch.bfloat16)

    def test_generate(self):
        x = torch.randint(0, 256, (1, 8))
        y = self.model.generate(x, max_new_tokens=4, do_sample=False)
        self.assertEqual(y.shape, (1, 12))
        self.assertTrue(torch.equal(y[:, :8], x))

    def test_gradients_finite(self):
        self.model.train()
        x = torch.randint(0, 256, (1, 16))
        out = self.model(x, labels=x)
        out.loss.backward()
        grads = [p.grad for p in self.model.parameters() if p.requires_grad]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

    def test_bf16_autocast(self):
        x = torch.randint(0, 256, (1, 16))
        with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
            out = self.model(x)
        self.assertTrue(torch.isfinite(out.logits.float()).all())

    def test_bf16_weights(self):
        model = PalimpsestForCausalLM(tiny_config()).to(torch.bfloat16).eval()
        x = torch.randint(0, 256, (1, 20))
        with torch.no_grad():
            out = model(x)
            logits, state = model.stream(x[:, :10], None)
            logits2, state = model.stream(x[:, 10:], state)
        self.assertEqual(out.logits.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(out.logits.float()).all())
        self.assertTrue(torch.isfinite(logits2.float()).all())
        self.assertEqual(state.memory_bytes(), model.state_bytes())

    def test_state_to_and_detach(self):
        expected = 2 * self.model.state_bytes()
        state = self.model.init_state(2, torch.device("cpu"))
        self.assertEqual(state.memory_bytes(), expected)
        state = state.to("cpu").detach_()
        self.assertEqual(state.memory_bytes(), expected)
        self.assertEqual(state.batch_size, 2)

    def test_empty_stream(self):
        x = torch.zeros((1, 0), dtype=torch.long)
        with torch.no_grad():
            logits, state = self.model.stream(x, None)
        self.assertEqual(logits.shape, (1, 0, 256))
        self.assertEqual(state.position_offset, 0)
        self.assertEqual(state.memory_bytes(), 0)

    def test_state_save_load(self):
        with torch.no_grad():
            _, state = self.model.stream(torch.randint(0, 256, (1, 20)), None)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "state.pt")
            state.save(path)
            loaded = type(state).load(path)
            x = torch.randint(0, 256, (1, 8))
            a, state_a = self.model.stream(x, state)
            b, state_b = self.model.stream(x, loaded)
        self.assertTrue(torch.allclose(a, b))
        self.assertEqual(state_a.position_offset, 28)
        self.assertEqual(state_b.position_offset, 28)

    def test_padding_mask_rejected(self):
        x = torch.randint(0, 256, (1, 8))
        mask = torch.ones_like(x)
        mask[0, 0] = 0
        with self.assertRaises(NotImplementedError):
            self.model(x, attention_mask=mask)

    def test_generate_stream_matches_full(self):
        x = torch.randint(0, 256, (1, 8))
        streamed = self.model.generate(x, max_new_tokens=6, do_sample=False)
        out = x
        with torch.no_grad():
            for _ in range(6):
                logits = self.model(out).logits[:, -1, :]
                out = torch.cat([out, logits.argmax(-1, keepdim=True)], dim=1)
        self.assertTrue(torch.equal(streamed, out))

    def test_position_embeddings(self):
        cfg = tiny_config(use_position_embeddings=True)
        model = PalimpsestForCausalLM(cfg).eval()
        x = torch.randint(0, 256, (1, 20))
        with torch.no_grad():
            full = model(x).logits
            a, st = model.stream(x[:, :8], None)
            b, _ = model.stream(x[:, 8:], st)
            streamed = torch.cat([a, b], dim=1)
        self.assertTrue(torch.allclose(full, streamed, atol=1e-5))

    def test_hard_selector(self):
        cfg = tiny_config(hard_write_selector=True)
        model = PalimpsestForCausalLM(cfg).eval()
        x = torch.randint(0, 256, (1, 12))
        with torch.no_grad():
            out = model(x)
        self.assertTrue(torch.isfinite(out.logits).all())


class TestKernel(unittest.TestCase):
    def test_delta_matches_scan(self):
        torch.manual_seed(1)
        B, T, d = 2, 70, 16
        q = torch.randn(B, T, d)
        k = torch.nn.functional.normalize(torch.randn(B, T, d), dim=-1)
        v = torch.randn(B, T, d)
        a = torch.rand(B, T) * 0.1 + 0.9
        b = torch.rand(B, T) * 0.9 + 0.1
        o1, s1 = scan_delta(q, k, v, a, b)
        o2, s2 = chunk_delta(q, k, v, a, b, 16)
        self.assertLess((o1 - o2).abs().max().item(), 1e-5)
        self.assertLess((s1 - s2).abs().max().item(), 1e-5)

    def test_package_kernel_matches_reference(self):
        try:
            from chunked_linear_attn import ChunkedLinearAttn
        except Exception as e:  # pragma: no cover
            self.skipTest(f"reference kernel unavailable: {e}")
        from palimpsest_ai import PalimpsestAttention

        torch.manual_seed(2)
        d, h = 32, 4
        ref = ChunkedLinearAttn(d, h, delta=False, chunk=16, rule="hebbian").eval()
        pkg = PalimpsestAttention(d, h, rule="hebbian", chunk_size=16).eval()
        pairs = {
            "q_proj": "wq",
            "k_proj": "wk",
            "v_proj": "wv",
            "o_proj": "o",
            "g_proj": "wg",
            "w_proj": "ww",
        }
        for new, old in pairs.items():
            getattr(pkg, new).load_state_dict(getattr(ref, old).state_dict())
        x = torch.randn(2, 21, d)
        with torch.no_grad():
            a = ref(x)
            b = pkg(x)
        self.assertTrue(torch.allclose(a, b, atol=1e-5))


class TestLegacy(unittest.TestCase):
    def test_legacy_checkpoint_parity(self):
        try:
            import t4_experiment
        except Exception as e:  # pragma: no cover
            self.skipTest(f"research harness unavailable: {e}")
        torch.manual_seed(3)
        legacy = t4_experiment.LM(
            vocab=256,
            d=64,
            h=4,
            n_layer=2,
            dff=128,
            kind="linear",
            delta=False,
            max_T=256,
            chunk=16,
            scan=False,
            use_pos=False,
            rope=False,
            rule="hebbian",
        ).eval()
        cfg = tiny_config()
        model = PalimpsestForCausalLM.from_legacy_state_dict(cfg, legacy.state_dict()).eval()
        x = torch.randint(0, 256, (2, 25))
        with torch.no_grad():
            a = legacy(x)
            b = model(x).logits
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def _legacy_arm(self, rule: str):
        try:
            import t4_experiment
        except Exception as e:  # pragma: no cover
            self.skipTest(f"research harness unavailable: {e}")
        torch.manual_seed(4)
        legacy = t4_experiment.LM(
            vocab=256,
            d=64,
            h=4,
            n_layer=2,
            dff=128,
            kind="linear",
            delta=(rule == "legacy-delta"),
            max_T=256,
            chunk=16,
            scan=False,
            use_pos=False,
            rope=False,
            rule=rule,
        ).eval()
        model = PalimpsestForCausalLM.from_legacy_state_dict(
            tiny_config(rule=rule), legacy.state_dict()
        ).eval()
        x = torch.randint(0, 256, (2, 33))
        with torch.no_grad():
            a = legacy(x)
            b = model(x).logits
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_delta_parity(self):
        self._legacy_arm("delta")

    def test_gated_delta_parity(self):
        self._legacy_arm("gated-delta")

    def test_legacy_delta_parity(self):
        self._legacy_arm("legacy-delta")


class TestTokenizer(unittest.TestCase):
    def test_roundtrip(self):
        tok = ByteTokenizer()
        text = "Palimpsest — memory stays flat.\n"
        ids = tok.encode(text)
        self.assertEqual(len(ids), len(text.encode("utf-8")))
        self.assertEqual(tok.decode(ids), text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
