#!/usr/bin/env python3
"""Tests for sampler/reference.py sampling half (s162).

Run: python3 -m unittest discover -s sampler -p 'test_*.py' -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402


class FixedRng:
    def __init__(self, u: float):
        self.u = u
        self.calls = 0

    def next_f64(self) -> float:
        self.calls += 1
        return self.u


class TestRng(unittest.TestCase):
    def test_splitmix64_known_vectors(self):
        rng = R.SplitMix64(0)
        self.assertEqual(rng.next_u64(), 0xE220A8397B1DCDAF)
        self.assertEqual(rng.next_u64(), 0x6E789E6AA1B965F4)
        r2 = R.SplitMix64(0)
        u = r2.next_f64()
        self.assertTrue(0.0 <= u < 1.0)
        r3 = R.SplitMix64(0)
        self.assertEqual(u, (r3.next_u64() >> 11) * (2.0 ** -53))
        self.assertEqual(R.SplitMix64(7).next_u64(), R.SplitMix64(7).next_u64())
        self.assertNotEqual(R.SplitMix64(7).next_u64(), R.SplitMix64(8).next_u64())
        with self.assertRaises(ValueError):
            R.SplitMix64(1.5)
        with self.assertRaises(ValueError):
            R.SplitMix64(True)


class TestMask(unittest.TestCase):
    def test_qwen3_mask_real_counts(self):
        tt = R.qwen3_token_types()
        self.assertEqual(len(tt), R.QWEN3_VOCAB)
        self.assertEqual(tt[151643], R.TOKEN_TYPE_CONTROL)
        self.assertEqual(tt[151645], R.TOKEN_TYPE_CONTROL)
        self.assertEqual(tt[151644], R.TOKEN_TYPE_CONTROL)
        self.assertEqual(tt[151654], R.TOKEN_TYPE_CONTROL)
        self.assertEqual(tt[151667], R.TOKEN_TYPE_USER_DEFINED)
        self.assertEqual(tt[151668], R.TOKEN_TYPE_USER_DEFINED)
        self.assertEqual(tt[151669], R.TOKEN_TYPE_UNUSED)
        self.assertEqual(tt[151935], R.TOKEN_TYPE_UNUSED)
        self.assertEqual(sum(tt.count(x) for x in (1, 2, 3, 4, 5, 6)), R.QWEN3_VOCAB)
        self.assertEqual(tt.count(R.TOKEN_TYPE_NORMAL), 151643)
        self.assertEqual(tt.count(R.TOKEN_TYPE_CONTROL), 20)
        self.assertEqual(tt.count(R.TOKEN_TYPE_USER_DEFINED), 6)
        self.assertEqual(tt.count(R.TOKEN_TYPE_UNUSED), 267)

        mask = R.build_mask(
            R.QWEN3_VOCAB,
            tt,
            padding_id=R.QWEN3_PADDING_TOKEN_ID,
            eos_ids=R.QWEN3_EOS_IDS,
        )
        self.assertEqual(len(mask), R.QWEN3_VOCAB)
        self.assertEqual(sum(mask), 18 + 267)  # control 20 - 2 EOS, + unused 267
        self.assertEqual(sum(mask), 285)
        for i in (0, 151642, 151643, 151645, 151657, 151658, 151665, 151666, 151667, 151668):
            self.assertFalse(mask[i], f"id {i} should be allowed")
        for i in (151644, 151646, 151654, 151656, 151659, 151664, 151669, 151935):
            self.assertTrue(mask[i], f"id {i} should be masked")
        # allow_ids overrides the mask, including padding
        m2 = R.build_mask(
            R.QWEN3_VOCAB, tt, padding_id=R.QWEN3_PADDING_TOKEN_ID,
            eos_ids=R.QWEN3_EOS_IDS, allow_ids=(R.QWEN3_IM_START, 151654),
        )
        self.assertFalse(m2[151644])
        self.assertFalse(m2[151654])

    def test_mask_synthetic_and_validation(self):
        tt = [R.TOKEN_TYPE_NORMAL, R.TOKEN_TYPE_USER_DEFINED, R.TOKEN_TYPE_UNUSED, R.TOKEN_TYPE_BYTE]
        self.assertEqual(R.build_mask(4, tt), [False, False, True, False])
        self.assertEqual(R.build_mask(4, tt, padding_id=1), [False, True, True, False])
        self.assertEqual(
            R.build_mask(4, tt, padding_id=1, eos_ids=(1,)), [False, False, True, False]
        )
        with self.assertRaises(ValueError):
            R.build_mask(0, [])
        with self.assertRaises(ValueError):
            R.build_mask(3, tt[:2])
        for bad_tt in ([0, 1, 1, 1], [7, 1, 1, 1], [True, 1, 1, 1]):
            with self.assertRaises(ValueError):
                R.build_mask(4, bad_tt)
        with self.assertRaises(ValueError):
            R.build_mask(4, tt, padding_id=-1)
        with self.assertRaises(ValueError):
            R.build_mask(4, tt, padding_id=4)
        with self.assertRaises(ValueError):
            R.build_mask(4, tt, eos_ids=(4,))
        with self.assertRaises(ValueError):
            R.build_mask(4, tt, allow_ids=(-1,))

    def test_masked_never_selected(self):
        tt = R.qwen3_token_types()
        mask = R.build_mask(
            R.QWEN3_VOCAB, tt, padding_id=R.QWEN3_PADDING_TOKEN_ID,
            eos_ids=R.QWEN3_EOS_IDS,
        )
        logits = [0.0] * R.QWEN3_VOCAB
        logits[R.QWEN3_IM_START] = 100.0  # control, masked
        logits[151645] = 1.0              # <|im_end|> EOS, allowed
        logits[R.QWEN3_THINK_START] = 2.0  # user_defined, allowed
        self.assertEqual(R.argmax_greedy(logits, mask), R.QWEN3_THINK_START)
        rng = R.SplitMix64(11)
        seen = {
            R.sample(logits, temperature=1.0, top_k=2, rng=rng, masked=mask)
            for _ in range(200)
        }
        self.assertTrue(seen <= {151645, R.QWEN3_THINK_START}, seen)
        self.assertIn(R.QWEN3_THINK_START, seen)
        # only a masked candidate has finite logit -> no sampleable candidate
        bad = [-math.inf] * R.QWEN3_VOCAB
        bad[R.QWEN3_IM_START] = 100.0
        with self.assertRaises(ValueError):
            R.argmax_greedy(bad, mask)
        with self.assertRaises(ValueError):
            R.sample(bad, temperature=1.0, rng=R.SplitMix64(1), masked=mask)


class TestGreedyAndRank(unittest.TestCase):
    def test_greedy_tie_and_edges(self):
        self.assertEqual(R.argmax_greedy([1.0, 3.0, 3.0, 2.0]), 1)
        self.assertEqual(R.argmax_greedy([3.0, 3.0]), 0)
        self.assertEqual(R.argmax_greedy([-math.inf, -math.inf, 2.0]), 2)
        self.assertEqual(R.argmax_greedy([-math.inf, 0.0]), 1)
        self.assertEqual(R.argmax_greedy([5.0, 4.0, 3.0], [True, False, False]), 1)
        for bad in ([], [math.nan, 1.0], [1.0, math.inf], [-math.inf, -math.inf],
                    [1.0, 2.0]):
            if bad == [1.0, 2.0]:
                with self.assertRaises(ValueError):
                    R.argmax_greedy(bad, [True, True])
            else:
                with self.assertRaises(ValueError):
                    R.argmax_greedy(bad)
        with self.assertRaises(ValueError):
            R.argmax_greedy([1.0, 2.0], [True])

    def test_rank_candidates(self):
        self.assertEqual(R.rank_candidates([2.0, 2.0, 1.0, 2.0]), [0, 1, 3, 2])
        self.assertEqual(R.rank_candidates([1.0, -math.inf, 2.0]), [2, 0])
        self.assertEqual(R.rank_candidates([1.0, 2.0], [True, False]), [1])
        with self.assertRaises(ValueError):
            R.rank_candidates([-math.inf, -math.inf])
        with self.assertRaises(ValueError):
            R.rank_candidates([1.0, 2.0], [True])

    def test_greedy_no_rng(self):
        fr = FixedRng(0.0)
        self.assertEqual(R.sample([1.0, 3.0, 3.0], temperature=0.0, rng=fr), 1)
        self.assertEqual(fr.calls, 0)
        self.assertEqual(R.sample([1.0, 3.0, 3.0], temperature=0.0), 1)


class TestFilters(unittest.TestCase):
    def test_top_k(self):
        ranked = R.rank_candidates([2.0, 2.0, 1.0, 2.0])
        self.assertEqual(R.top_k_filter(ranked, 2), [0, 1])
        self.assertEqual(R.top_k_filter(ranked, 3), [0, 1, 3])
        self.assertEqual(R.top_k_filter(ranked, 0), ranked)
        self.assertEqual(R.top_k_filter(ranked, None), ranked)
        self.assertEqual(R.top_k_filter(ranked, 99), ranked)
        for bad in (-1, 1.5, "2", True):
            with self.assertRaises(ValueError):
                R.top_k_filter(ranked, bad)

    def test_top_p_uniform_boundaries(self):
        ranked = R.rank_candidates([0.0, 0.0])
        self.assertEqual(R.top_p_filter(ranked, [0.0, 0.0], 0.5), [0])
        self.assertEqual(R.top_p_filter(ranked, [0.0, 0.0], 0.5000001), [0, 1])
        self.assertEqual(R.top_p_filter(ranked, [0.0, 0.0], 1.0), [0, 1])
        self.assertEqual(R.top_p_filter(ranked, [0.0, 0.0], None), [0, 1])
        r4 = R.rank_candidates([0.0, 0.0, 0.0, 0.0])
        self.assertEqual(R.top_p_filter(r4, [0.0] * 4, 0.25), [0])
        self.assertEqual(R.top_p_filter(r4, [0.0] * 4, 0.26), [0, 1])
        self.assertEqual(R.top_p_filter(r4, [0.0] * 4, 0.5), [0, 1])
        self.assertEqual(R.top_p_filter(r4, [0.0] * 4, 0.51), [0, 1, 2])
        self.assertEqual(R.top_p_filter(r4, [0.0] * 4, 1e-9), [0])
        for bad in (0.0, -0.1, 1.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                R.top_p_filter(r4, [0.0] * 4, bad)

    def test_top_p_skewed(self):
        sk = [math.log(3.0), 0.0]
        rk = R.rank_candidates(sk)
        self.assertEqual(R.top_p_filter(rk, sk, 0.7), [0])
        self.assertEqual(R.top_p_filter(rk, sk, 0.8), [0, 1])
        self.assertEqual(R.top_p_filter(rk, sk, 1.0), [0, 1])

    def test_top_k_runs_before_top_p(self):
        scores = [2.0, 1.5, 1.4, 0.0]
        ranked = R.top_k_filter(R.rank_candidates(scores), 2)
        kept = R.top_p_filter(ranked, scores, 0.55)
        self.assertEqual(kept, [0])
        # over the full 4-way softmax p=0.55 would keep two tokens
        full = R.rank_candidates(scores)
        self.assertEqual(R.top_p_filter(full, scores, 0.55), [0, 1])


class TestSampling(unittest.TestCase):
    def test_inverse_cdf_mapping(self):
        scores = [0.0, 0.0]
        for u, want in ((0.0, 0), (0.499999, 0), (0.5, 1), (0.999999, 1)):
            r = FixedRng(u)
            self.assertEqual(R.sample_from_scores([0, 1], scores, r), want)
            self.assertEqual(r.calls, 1)
        r = FixedRng(0.5)
        self.assertEqual(R.sample_from_scores([0], scores, r), 0)
        self.assertEqual(r.calls, 0)
        # canonical ascending id order independent of candidate list order
        s2 = [-math.inf, 0.0, 1.0]
        r1, r2 = FixedRng(0.6), FixedRng(0.6)
        self.assertEqual(
            R.sample_from_scores([2, 1], s2, r1),
            R.sample_from_scores([1, 2], s2, r2),
        )
        self.assertEqual(r1.calls, 1)

    def test_rng_consumption(self):
        fr = FixedRng(0.9)
        self.assertEqual(R.sample([1.0, 3.0, 2.0], temperature=1.0, top_k=1, rng=fr), 1)
        self.assertEqual(fr.calls, 0)
        fr = FixedRng(0.9)
        R.sample([1.0, 3.0, 2.0], temperature=1.0, rng=fr)
        self.assertEqual(fr.calls, 1)

    def test_distribution_empirical(self):
        logits = [math.log(0.5), math.log(0.25), math.log(0.125), math.log(0.125)]
        probs = (0.5, 0.25, 0.125, 0.125)
        n = 40000
        rng = R.SplitMix64(12345)
        counts = [0] * 4
        for _ in range(n):
            counts[R.sample(logits, temperature=1.0, rng=rng)] += 1
        for c, p in zip(counts, probs):
            self.assertLess(abs(c / n - p), 0.015, (counts, p))

    def test_top_k_limits_support(self):
        logits = [math.log(0.5), math.log(0.25), math.log(0.125), math.log(0.125)]
        n = 30000
        rng = R.SplitMix64(999)
        counts = [0] * 4
        for _ in range(n):
            counts[R.sample(logits, temperature=1.0, top_k=2, rng=rng)] += 1
        self.assertEqual(counts[2] + counts[3], 0)
        self.assertLess(abs(counts[0] / n - 2.0 / 3.0), 0.02)
        self.assertLess(abs(counts[1] / n - 1.0 / 3.0), 0.02)

    def test_top_p_limits_support(self):
        rng = R.SplitMix64(5)
        seen = {R.sample([0.0] * 4, temperature=1.0, top_p=0.51, rng=rng) for _ in range(2000)}
        self.assertEqual(seen, {0, 1, 2})
        rng = R.SplitMix64(7)
        seen = {R.sample([0.0] * 4, temperature=1.0, top_p=0.25, rng=rng) for _ in range(500)}
        self.assertEqual(seen, {0})

    def test_temperature(self):
        hot = {R.sample([2.0, 1.0, 0.0], temperature=1e6, rng=R.SplitMix64(i))
               for i in range(2000)}
        self.assertEqual(hot, {0, 1, 2})
        cold = {R.sample([2.0, 1.0, 0.0], temperature=1e-6, rng=R.SplitMix64(i))
                for i in range(100)}
        self.assertEqual(cold, {0})
        for bad in (-1.0, math.nan, math.inf):
            with self.assertRaises(ValueError):
                R.sample([0.0, 1.0], temperature=bad)
        with self.assertRaises(ValueError):
            R.sample([0.0, 1.0], temperature=1.0)

    def test_validation_and_determinism(self):
        with self.assertRaises(ValueError):
            R.sample([])
        with self.assertRaises(ValueError):
            R.sample([0.0, math.nan], temperature=1.0, rng=R.SplitMix64(1))
        with self.assertRaises(ValueError):
            R.sample([0.0, math.inf], temperature=1.0, rng=R.SplitMix64(1))
        with self.assertRaises(ValueError):
            R.sample([0.0, 1.0], temperature=1.0, top_k=-1, rng=R.SplitMix64(1))
        with self.assertRaises(ValueError):
            R.sample([0.0, 1.0], temperature=1.0, top_p=0.0, rng=R.SplitMix64(1))
        with self.assertRaises(ValueError):
            R.sample([0.0, 1.0], temperature=1.0, rng=R.SplitMix64(1), masked=[True])

        def seq(seed, n=50):
            rng = R.SplitMix64(seed)
            lg = [0.1, 0.2, 0.3, -0.1, 0.0]
            return [R.sample(lg, temperature=0.8, top_k=4, top_p=0.95, rng=rng)
                    for _ in range(n)]

        self.assertEqual(seq(42), seq(42))
        self.assertNotEqual(seq(42), seq(43))
        # -inf logits have zero probability and are never selected
        rng = R.SplitMix64(3)
        got = {R.sample([-math.inf, 0.0, -math.inf, 0.0], temperature=1.0, rng=rng)
               for _ in range(100)}
        self.assertEqual(got, {1, 3})


class TestGolden(unittest.TestCase):
    def test_golden_lines_deterministic(self):
        a = R.golden_lines()
        b = R.golden_lines()
        self.assertEqual(a, b)
        self.assertTrue(all(isinstance(x, str) for x in a))
        self.assertTrue(any("rng splitmix64 seed=0" in x for x in a))
        self.assertTrue(any("stop eos" in x for x in a))


if __name__ == "__main__":
    unittest.main(verbosity=2)
