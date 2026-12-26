#!/usr/bin/env python3
"""Tests for perf-attention/attn_ref.py (s148, s151).

Run: python3 -m unittest discover -s perf-attention -p 'test_*.py' -v
"""
from __future__ import annotations

import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import attn_ref as A  # noqa: E402

MIB = 1024 * 1024


class TestOnlineVsNaive(unittest.TestCase):
    def test_qwen3_shape_block_variants(self):
        nq, nkv, d, ctx = 16, 8, 128, 64
        q, k, v = A.make_inputs(nq, nkv, d, ctx, seed=1)
        scale = 1.0 / math.sqrt(d)
        naive, st_n = A.attn_decode_naive(q, k, v, scale)
        self.assertEqual(st_n.k_row_loads, nq * ctx)
        self.assertEqual(st_n.v_row_loads, nq * ctx)
        self.assertEqual(st_n.scratch_peak, 2 * ctx)
        self.assertEqual(st_n.exp_calls, nq * ctx)
        self.assertEqual(st_n.prob_writes, nq * ctx)
        self.assertGreater(A.max_abs_diff(naive, naive), -1.0)
        mag = max(abs(x) for row in naive for x in row)
        self.assertGreater(mag, 0.0)
        for block in (1, 4, 16, 32):
            online, st = A.attn_decode_online(q, k, v, scale, block=block)
            diff = A.max_abs_diff(naive, online)
            self.assertLess(diff, 1e-12, (block, diff))
            self.assertEqual(st.k_row_loads, nq * ctx)
            self.assertEqual(st.v_row_loads, nq * ctx)
            self.assertEqual(st.scratch_peak, 2 * block)
            self.assertEqual(st.score_writes, nq * ctx)
            self.assertEqual(st.prob_writes, 0)  # no probs array
            self.assertGreaterEqual(st.rescale_events, nq)
            self.assertLessEqual(st.rescale_events, nq * math.ceil(ctx / block))

    def test_single_token_and_tails(self):
        nq, nkv, d, ctx = 4, 2, 8, 1
        q, k, v = A.make_inputs(nq, nkv, d, ctx, seed=2)
        scale = 1.0 / math.sqrt(d)
        naive, _ = A.attn_decode_naive(q, k, v, scale)
        online, _ = A.attn_decode_online(q, k, v, scale, block=4)
        shared, _ = A.attn_decode_gqa_shared(q, k, v, scale, block=4)
        group = nq // nkv
        for j in range(nq):
            want = v[j // group][0]
            for got in (naive[j], online[j], shared[j]):
                self.assertLess(A.max_abs_diff([got], [want]), 1e-14)
        for ctx2, block in ((5, 64), (37, 16), (23, 8)):
            nq2, nkv2, d2 = 8, 2, 16
            q2, k2, v2 = A.make_inputs(nq2, nkv2, d2, ctx2, seed=3 + ctx2)
            scale2 = 1.0 / math.sqrt(d2)
            naive2, _ = A.attn_decode_naive(q2, k2, v2, scale2)
            online2, _ = A.attn_decode_online(q2, k2, v2, scale2, block=block)
            shared2, st = A.attn_decode_gqa_shared(q2, k2, v2, scale2, block=block)
            self.assertLess(A.max_abs_diff(naive2, online2), 1e-12)
            self.assertEqual(shared2, online2)
            self.assertEqual(st.k_row_loads, nkv2 * ctx2)
            self.assertEqual(st.v_row_loads, nkv2 * ctx2)

    def test_equal_scores_and_large_scale(self):
        nq, nkv, d, ctx = 4, 2, 8, 12
        q = [[1.0] + [0.0] * (d - 1) for _ in range(nq)]
        krow = [0.5] + [0.0] * (d - 1)
        k = [[list(krow) for _ in range(ctx)] for _ in range(nkv)]
        v = [[[float(s + 1) + i for i in range(d)] for s in range(ctx)] for _ in range(nkv)]
        naive, _ = A.attn_decode_naive(q, k, v, 1.0)
        online, _ = A.attn_decode_online(q, k, v, 1.0, block=5)
        self.assertLess(A.max_abs_diff(naive, online), 1e-12)
        group = nq // nkv
        for j in range(nq):
            want = [sum(v[j // group][s][i] for s in range(ctx)) / ctx for i in range(d)]
            self.assertLess(A.max_abs_diff([online[j]], [want]), 1e-12)
        q2, k2, v2 = A.make_inputs(nq, nkv, d, ctx, seed=9)
        naive2, _ = A.attn_decode_naive(q2, k2, v2, 10000.0)
        online2, _ = A.attn_decode_online(q2, k2, v2, 10000.0, block=4)
        self.assertLess(A.max_abs_diff(naive2, online2), 1e-9)
        self.assertTrue(all(math.isfinite(x) for row in online2 for x in row))


class TestGqaShared(unittest.TestCase):
    def test_shared_equals_online_qwen3(self):
        nq, nkv, d, ctx, block = 16, 8, 128, 64, 16
        q, k, v = A.make_inputs(nq, nkv, d, ctx, seed=4)
        scale = 1.0 / math.sqrt(d)
        online, st_on = A.attn_decode_online(q, k, v, scale, block=block)
        shared, st_sh = A.attn_decode_gqa_shared(q, k, v, scale, block=block)
        self.assertEqual(shared, online)  # same per-head arithmetic order
        self.assertEqual(st_on.k_row_loads, nq * ctx)
        self.assertEqual(st_sh.k_row_loads, nkv * ctx)
        self.assertEqual(st_on.v_row_loads, nq * ctx)
        self.assertEqual(st_sh.v_row_loads, nkv * ctx)
        self.assertEqual(st_on.k_row_loads // st_sh.k_row_loads, 2)
        self.assertEqual(st_on.v_row_loads // st_sh.v_row_loads, 2)
        self.assertEqual(st_on.scratch_peak, 2 * block)
        self.assertEqual(st_sh.scratch_peak, 2 * (nq // nkv) * block)
        self.assertEqual(st_on.exp_calls, st_sh.exp_calls)
        self.assertEqual(st_on.rescale_events, st_sh.rescale_events)
        self.assertEqual(st_on.rescale_ops, st_sh.rescale_ops)

    def test_group_sizes_exact_and_ratio(self):
        for nq, nkv, d, ctx, block in (
            (8, 2, 16, 20, 8),
            (6, 2, 8, 10, 4),
            (4, 4, 8, 9, 4),
        ):
            q, k, v = A.make_inputs(nq, nkv, d, ctx, seed=nq * 100 + nkv)
            scale = 1.0 / math.sqrt(d)
            online, st_on = A.attn_decode_online(q, k, v, scale, block=block)
            shared, st_sh = A.attn_decode_gqa_shared(q, k, v, scale, block=block)
            self.assertEqual(shared, online)
            group = nq // nkv
            self.assertEqual(st_sh.k_row_loads, nkv * ctx)
            self.assertEqual(st_on.k_row_loads, nq * ctx)
            self.assertEqual(st_on.k_row_loads // st_sh.k_row_loads, group)
            self.assertEqual(st_on.v_row_loads // st_sh.v_row_loads, group)

    def test_rescale_events_monotonic_scores(self):
        nq, nkv, d, ctx = 2, 1, 8, 12
        q = [[1.0] + [0.0] * (d - 1) for _ in range(nq)]
        k = [[[0.5 * s] + [0.0] * (d - 1) for s in range(ctx)]]
        v = [[[float(s) for _ in range(d)] for s in range(ctx)]]
        naive, _ = A.attn_decode_naive(q, k, v, 1.0)
        for block, per_head in ((1, ctx), (4, math.ceil(ctx / 4)), (16, 1)):
            online, st = A.attn_decode_online(q, k, v, 1.0, block=block)
            self.assertLess(A.max_abs_diff(naive, online), 1e-12)
            self.assertEqual(st.rescale_events, nq * per_head)
            shared, st_sh = A.attn_decode_gqa_shared(q, k, v, 1.0, block=block)
            self.assertEqual(shared, online)
            self.assertEqual(st_sh.rescale_events, nq * per_head)


class TestTrafficModel(unittest.TestCase):
    def test_qwen3_exact_numbers(self):
        t = A.traffic_model(**A.QWEN3_06B, ctx=128, elem_bytes=4)
        self.assertEqual(t.kv_per_token_bytes, 224 * 1024)  # 224 KiB f32
        self.assertEqual(t.kv_read_naive_bytes, 56 * MIB)
        self.assertEqual(t.kv_read_shared_bytes, 28 * MIB)
        self.assertEqual(t.kv_load_ratio, 2)
        self.assertEqual(t.scratch_naive_bytes, 2 * 128 * 4)
        self.assertEqual(t.scratch_online_bytes, 2 * 16 * 4)
        self.assertEqual(t.scratch_shared_bytes, 2 * 2 * 16 * 4)
        t16 = A.traffic_model(**A.QWEN3_06B, ctx=128, elem_bytes=2)
        self.assertEqual(t16.kv_per_token_bytes, 112 * 1024)  # 112 KiB f16
        self.assertEqual(t16.kv_read_naive_bytes, 28 * MIB)
        self.assertEqual(t16.kv_read_shared_bytes, 14 * MIB)
        t512 = A.traffic_model(**A.QWEN3_06B, ctx=512, elem_bytes=4)
        self.assertEqual(t512.kv_read_shared_bytes, 4 * t.kv_read_shared_bytes)
        self.assertEqual(t512.kv_per_token_bytes, t.kv_per_token_bytes)
        self.assertEqual(A.QWEN3_QUANT_WEIGHT_BYTES, 390_491_136)
        naive_frac = t.kv_read_naive_bytes / A.QWEN3_QUANT_WEIGHT_BYTES
        shared_frac = t.kv_read_shared_bytes / A.QWEN3_QUANT_WEIGHT_BYTES
        self.assertTrue(0.145 < naive_frac < 0.155)  # ~15.0% of weights at ctx128
        self.assertTrue(0.070 < shared_frac < 0.080)  # ~7.5%

    def test_validation(self):
        with self.assertRaises(ValueError):
            A.traffic_model(nq=3, nkv=2, d=8, layers=1, ctx=4)
        with self.assertRaises(ValueError):
            A.traffic_model(**A.QWEN3_06B, ctx=4, elem_bytes=3)
        with self.assertRaises(ValueError):
            A.traffic_model(**A.QWEN3_06B, ctx=0)
        with self.assertRaises(ValueError):
            A.traffic_model(**A.QWEN3_06B, ctx=4, block=0)
        q, k, v = A.make_inputs(4, 2, 8, 5, seed=0)
        for fn in (A.attn_decode_online, A.attn_decode_gqa_shared):
            for bad in (0, -1, 1.5, True):
                with self.assertRaises(ValueError):
                    fn(q, k, v, 1.0, block=bad)
        q_bad, k_bad, v_bad = A.make_inputs(5, 2, 8, 5, seed=0)
        with self.assertRaises(ValueError):
            A.attn_decode_naive(q_bad, k_bad, v_bad, 1.0)
        with self.assertRaises(ValueError):
            A.attn_decode_naive([], [], [], 1.0)
        with self.assertRaises(ValueError):
            A.max_abs_diff([[1.0]], [[1.0, 2.0]])


class TestGolden(unittest.TestCase):
    def test_golden_deterministic(self):
        a = A.golden_lines()
        b = A.golden_lines()
        self.assertEqual(a, b)
        self.assertTrue(any("max_abs_vs_naive" in x for x in a))
        self.assertTrue(any("loads naive=24 shared=12" in x for x in a))


if __name__ == "__main__":
    unittest.main(verbosity=2)
