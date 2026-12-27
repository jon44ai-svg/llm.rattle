#!/usr/bin/env python3
"""Tests for sampler/reference.py stop/EOS half (s161).

Run: python3 -m unittest discover -s sampler -p 'test_*.py' -v
"""
from __future__ import annotations

import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402


class TestStopEos(unittest.TestCase):
    def test_qwen3_constants(self):
        self.assertEqual(R.QWEN3_EOS_IDS, frozenset({151645, 151643}))
        self.assertNotIn(R.QWEN3_IM_START, R.QWEN3_EOS_IDS)
        self.assertNotIn(R.QWEN3_PADDING_TOKEN_ID, R.QWEN3_EOS_IDS)
        self.assertNotIn(R.QWEN3_THINK_START, R.QWEN3_EOS_IDS)

    def test_eos_check(self):
        m = R.check_stop([5, 151645], R.QWEN3_EOS_IDS)
        self.assertEqual(m, R.StopMatch("eos", (151645,), 1, 2))
        m = R.check_stop([5, 151643], R.QWEN3_EOS_IDS)
        self.assertEqual(m, R.StopMatch("eos", (151643,), 1, 2))
        self.assertIsNone(R.check_stop([5, 151644], R.QWEN3_EOS_IDS))
        self.assertIsNone(R.check_stop([5, 151654], R.QWEN3_EOS_IDS))
        self.assertIsNone(R.check_stop([], R.QWEN3_EOS_IDS))
        self.assertIsNone(R.check_stop([151645], ()))  # empty EOS set
        self.assertEqual(R.check_stop([151645], (151645,)).kind, "eos")

    def test_stop_sequences_longest_suffix(self):
        seqs = [[7, 8], [8]]
        m = R.check_stop([1, 7, 8], R.QWEN3_EOS_IDS, seqs)
        self.assertEqual(m, R.StopMatch("stop", (7, 8), 2, 1))
        m = R.check_stop([1, 2, 8], R.QWEN3_EOS_IDS, seqs)
        self.assertEqual(m, R.StopMatch("stop", (8,), 1, 2))
        self.assertIsNone(R.check_stop([1, 7], R.QWEN3_EOS_IDS, seqs))
        self.assertIsNone(R.check_stop([7, 8, 9], R.QWEN3_EOS_IDS, seqs))
        m = R.check_stop([7, 8], R.QWEN3_EOS_IDS, seqs)
        self.assertEqual(m, R.StopMatch("stop", (7, 8), 2, 0))
        m = R.check_stop([1, 2, 3], (), [[1, 2, 3]])
        self.assertEqual(m, R.StopMatch("stop", (1, 2, 3), 3, 0))
        m = R.check_stop([1, 2, 8], (), [[2, 8], [8]])
        self.assertEqual(m, R.StopMatch("stop", (2, 8), 2, 1))

    def test_eos_precedence_and_validation(self):
        # EOS last token wins even when a stop sequence ends with it
        m = R.check_stop([151644, 151645], R.QWEN3_EOS_IDS, [[151644, 151645]])
        self.assertEqual(m, R.StopMatch("eos", (151645,), 1, 2))
        for bad in ([[]], [[1, -1]], ["ab"], [[1.5]], [[True]]):
            with self.assertRaises(ValueError):
                R.check_stop([1], (), bad)
        for bad_ids in ([-1], [1.5], [True]):
            with self.assertRaises(ValueError):
                R.check_stop(bad_ids, (), [])
        with self.assertRaises(ValueError):
            R.check_stop([1], (-1,), [])
        with self.assertRaises(ValueError):
            R.check_stop([1], (1.5,), [])

    def test_stop_matcher_incremental(self):
        m = R.StopMatcher(R.QWEN3_EOS_IDS, [[7, 8], [8]])
        self.assertIsNone(m.feed(1))
        self.assertIsNone(m.feed(7))
        s = m.feed(8)
        self.assertEqual(s, R.StopMatch("stop", (7, 8), 2, 1))
        self.assertEqual(m.ids, [1, 7, 8])
        with self.assertRaises(ValueError):
            m.feed(9)
        m2 = R.StopMatcher(R.QWEN3_EOS_IDS)
        self.assertIsNone(m2.feed(5))
        self.assertEqual(m2.feed(151645), R.StopMatch("eos", (151645,), 1, 2))
        for bad in (-1, 1.5, True, "x"):
            m3 = R.StopMatcher()
            with self.assertRaises(ValueError):
                m3.feed(bad)
        with self.assertRaises(ValueError):
            R.StopMatcher([], [[]])
        with self.assertRaises(ValueError):
            R.StopMatcher([], [[-1]])
        with self.assertRaises(ValueError):
            R.StopMatcher((-1,))

    def test_generate_loop(self):
        def scripted(tokens):
            it = iter(tokens)
            calls = []

            def nxt(ids):
                calls.append(ids)
                return next(it)

            return nxt, calls

        nxt, calls = scripted([10, 11, 7, 8, 99])
        g = R.generate(nxt, 10, R.QWEN3_EOS_IDS, [[7, 8]])
        self.assertEqual(g.ids, (10, 11, 7, 8))
        self.assertEqual(g.reason, "stop")
        self.assertEqual(g.stop, R.StopMatch("stop", (7, 8), 2, 2))
        self.assertEqual(calls, [(), (10,), (10, 11), (10, 11, 7)])

        nxt, calls = scripted([10, 151645, 99])
        g = R.generate(nxt, 5, R.QWEN3_EOS_IDS)
        self.assertEqual(g.ids, (10, 151645))
        self.assertEqual(g.reason, "eos")
        self.assertEqual(g.stop.keep_len, 2)
        self.assertEqual(len(calls), 2)

        nxt, _ = scripted([1, 2, 3])
        g = R.generate(nxt, 2)
        self.assertEqual(g.ids, (1, 2))
        self.assertEqual(g.reason, "max_new")
        self.assertIsNone(g.stop)

        g = R.generate(lambda _: 1, 0)
        self.assertEqual(g.ids, ())
        self.assertEqual(g.reason, "max_new")

        nxt, _ = scripted([1, 151645])
        g = R.generate(nxt, 2, R.QWEN3_EOS_IDS)
        self.assertEqual(g.reason, "eos")
        with self.assertRaises(ValueError):
            R.generate(lambda _: 1, -1)
        with self.assertRaises(ValueError):
            R.generate(lambda _: -1, 1)

    def test_mask_plus_greedy_stop(self):
        tt = [R.TOKEN_TYPE_NORMAL, R.TOKEN_TYPE_CONTROL, R.TOKEN_TYPE_CONTROL,
              R.TOKEN_TYPE_USER_DEFINED]
        mask = R.build_mask(4, tt, eos_ids=(1,))
        # id 1 = control EOS (allowed), id 2 = control (masked), id 3 = user_defined
        logits = [0.0, 1.0, 100.0, 2.0]
        self.assertEqual(R.argmax_greedy(logits, mask), 3)
        logits2 = [0.0, 1.0, 100.0, 0.5]
        self.assertEqual(R.argmax_greedy(logits2, mask), 1)
        self.assertEqual(R.check_stop([0, 1], (1,)).kind, "eos")

    def test_qwen3_real_mask_stop_ids(self):
        tt = R.qwen3_token_types()
        mask = R.build_mask(
            R.QWEN3_VOCAB, tt, padding_id=R.QWEN3_PADDING_TOKEN_ID,
            eos_ids=R.QWEN3_EOS_IDS,
        )
        self.assertFalse(mask[151645])
        self.assertFalse(mask[151643])
        self.assertTrue(mask[151644])
        self.assertTrue(mask[151654])
        self.assertFalse(mask[151667])
        self.assertFalse(mask[151668])
        self.assertTrue(mask[151669])
        self.assertEqual(sum(mask), 285)


if __name__ == "__main__":
    unittest.main(verbosity=2)
