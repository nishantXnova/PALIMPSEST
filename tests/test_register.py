"""Tests for the bounded register and the hybrid read.

Run:  python -m pytest tests -q
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from hybrid_layer import HybridMemory  # noqa: E402
from register import Register, unit  # noqa: E402


class TestRegister(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.d = 8
        self.keys = unit(rng.standard_normal((20, self.d)))
        self.eye = np.eye(20)

    def test_exact_roundtrip_and_deferral(self) -> None:
        reg = Register(4, self.d, 20, policy="lfu")
        for i in range(4):
            reg.write(self.keys[i], self.eye[i])
        for i in range(4):
            value, score = reg.read(self.keys[i])
            self.assertIsNotNone(value)
            self.assertEqual(int(np.argmax(value)), i)
            self.assertGreater(score, 0.99)
        unknown, _ = reg.read(self.keys[19])
        self.assertIsNone(unknown)

    def test_overwrite_keeps_latest(self) -> None:
        reg = Register(2, self.d, 20)
        reg.write(self.keys[0], self.eye[0])
        reg.write(self.keys[0], self.eye[1])
        value, _ = reg.read(self.keys[0])
        self.assertEqual(int(np.argmax(value)), 1)
        self.assertEqual(reg.stats["update"], 1)

    def test_lfu_protects_a_hot_key(self) -> None:
        reg = Register(2, self.d, 20, policy="lfu")
        reg.write(self.keys[0], self.eye[0])
        reg.write(self.keys[1], self.eye[1])
        for _ in range(5):
            reg.read(self.keys[0])
        reg.write(self.keys[2], self.eye[2])  # evicts the cold key
        value, _ = reg.read(self.keys[0])
        self.assertIsNotNone(value)
        self.assertEqual(int(np.argmax(value)), 0)

    def test_ring_evicts_the_hot_key(self) -> None:
        reg = Register(2, self.d, 20, policy="ring")
        reg.write(self.keys[0], self.eye[0])
        reg.write(self.keys[1], self.eye[1])
        for _ in range(5):
            reg.read(self.keys[0])
        reg.write(self.keys[2], self.eye[2])
        value, _ = reg.read(self.keys[0])
        self.assertIsNone(value)

    def test_novelty_skips_when_full(self) -> None:
        reg = Register(1, self.d, 20, policy="novelty")
        reg.write(self.keys[0], self.eye[0])
        reg.write(self.keys[1], self.eye[1])
        self.assertEqual(reg.stats["skip"], 1)
        value, _ = reg.read(self.keys[1])
        self.assertIsNone(value)


class TestHybridRead(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        self.d = 8
        self.keys = unit(rng.standard_normal((6, self.d)))
        self.eye = np.eye(6)

    def test_window_is_positional_and_exact(self) -> None:
        mem = HybridMemory(self.d, 6, window=2, slots=0)
        for t in range(4):
            mem.write(self.keys[t], self.eye[t])
        # last two positions are exact
        value, source = mem.read(self.keys[3], pos=3)
        self.assertEqual(source, "window")
        self.assertEqual(int(np.argmax(value)), 3)
        # older positions fall through to the state
        value, source = mem.read(self.keys[0], pos=0)
        self.assertEqual(source, "state")

    def test_register_hit_beats_state(self) -> None:
        mem = HybridMemory(self.d, 6, window=1, slots=2)
        for t in range(6):
            mem.write(self.keys[t], self.eye[t])
        # keys 4 and 5 are resident; a content query returns the exact value
        value, source = mem.read(self.keys[5])
        self.assertEqual(source, "register")
        self.assertEqual(int(np.argmax(value)), 5)

    def test_state_is_the_last_resort(self) -> None:
        mem = HybridMemory(self.d, 6, window=1, slots=1)
        for t in range(3):
            mem.write(self.keys[t], self.eye[t])
        value, source = mem.read(self.keys[0], pos=0)
        self.assertEqual(source, "state")
        self.assertEqual(value.shape, (6,))

    def test_empty_memory_defers_to_zero_state(self) -> None:
        mem = HybridMemory(self.d, 6, window=2, slots=2)
        value, source = mem.read(self.keys[0])
        self.assertEqual(source, "state")
        self.assertTrue(np.allclose(value, 0.0))


if __name__ == "__main__":
    unittest.main()
