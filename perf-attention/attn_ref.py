#!/usr/bin/env python3
"""Reference oracle for decode attention KV optimizations (s148, s151).

Pure stdlib, float64. Normative spec/design: README.md.

  attn_decode_naive  -- current shape: per-head, two passes over K then V
                        (scores array + softmax probs array).
  attn_decode_online -- s148: block online softmax, one pass over KV per
                        head, O(block) score/weight scratch, no O(ctx) arrays.
  attn_decode_gqa_shared -- s151: same per-head arithmetic/order as online,
                        but K/V rows are loaded once per KV head and shared
                        across the contiguous Q-head group (j//group), cutting
                        K/V row loads by group = nq/nkv.

The Python values are float64. The accumulation order a Rattle kernel must
follow is stated in README.md ("Arithmetic order"); online vs naive differ
in rounding only (f64 tests bound max_abs <= 1e-12), while shared vs
per-head online are bit-identical here because each head performs the same
operation sequence on the same values.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MASK64 = (1 << 64) - 1

# Qwen3-0.6B Q4_K_M shapes (archive/transformer/DESIGN.md) + perf-repack weight bytes
QWEN3_06B = dict(layers=28, nq=16, nkv=8, d=128)
QWEN3_QUANT_WEIGHT_BYTES = 1_490_944 * 144 + 837_120 * 210  # 390,491,136 B


class SplitMix64:
    """Deterministic input generator (same RNG as sampler/reference.py)."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_f64(self) -> float:
        return (self.next_u64() >> 11) * (2.0 ** -53)


@dataclass
class AttnStats:
    k_row_loads: int = 0
    v_row_loads: int = 0
    score_writes: int = 0
    prob_writes: int = 0
    exp_calls: int = 0
    rescale_events: int = 0
    rescale_ops: int = 0
    scratch_peak: int = 0

    def note_scratch(self, floats: int) -> None:
        if floats > self.scratch_peak:
            self.scratch_peak = floats


def make_inputs(nq: int, nkv: int, d: int, ctx: int, seed: int = 0):
    rng = SplitMix64(seed)

    def vec():
        return [rng.next_f64() * 2.0 - 1.0 for _ in range(d)]

    q = [vec() for _ in range(nq)]
    k_heads = [[vec() for _ in range(ctx)] for _ in range(nkv)]
    v_heads = [[vec() for _ in range(ctx)] for _ in range(nkv)]
    return q, k_heads, v_heads


def _dims(q, k_heads, v_heads):
    if not q or not q[0] or not k_heads or not k_heads[0] or not k_heads[0][0]:
        raise ValueError("empty q/k/v")
    nq, nkv, d, ctx = len(q), len(k_heads), len(q[0]), len(k_heads[0])
    if nq % nkv != 0:
        raise ValueError("nq must be a multiple of nkv")
    if len(v_heads) != nkv:
        raise ValueError("v_heads nkv mismatch")
    for row in q:
        if len(row) != d:
            raise ValueError("q row width mismatch")
    for kv in range(nkv):
        if len(k_heads[kv]) != ctx or len(v_heads[kv]) != ctx:
            raise ValueError("ctx mismatch")
        for row in k_heads[kv]:
            if len(row) != d:
                raise ValueError("k row width mismatch")
        for row in v_heads[kv]:
            if len(row) != d:
                raise ValueError("v row width mismatch")
    return nq, nkv, d, ctx, nq // nkv


def attn_decode_naive(q, k_heads, v_heads, scale: float, stats=None):
    """Per-head two-pass decode attention (scores[] + softmax probs[])."""
    nq, nkv, d, ctx, group = _dims(q, k_heads, v_heads)
    st = stats if stats is not None else AttnStats()
    outs = []
    for j in range(nq):
        kv = j // group
        k = k_heads[kv]
        v = v_heads[kv]
        qj = q[j]
        st.note_scratch(2 * ctx)  # scores(ctx) + probs(ctx)
        scores = []
        for s in range(ctx):
            ks = k[s]
            st.k_row_loads += 1
            dot = 0.0
            for i in range(d):
                dot += qj[i] * ks[i]
            scores.append(dot * scale)
            st.score_writes += 1
        mx = max(scores)
        probs = []
        denom = 0.0
        for sc in scores:
            e = math.exp(sc - mx)
            st.exp_calls += 1
            probs.append(e)
            denom += e
            st.prob_writes += 1
        o = [0.0] * d
        for s in range(ctx):
            p = probs[s] / denom
            vs = v[s]
            st.v_row_loads += 1
            for i in range(d):
                o[i] += p * vs[i]
        outs.append(o)
    return outs, st


def attn_decode_online(q, k_heads, v_heads, scale: float, block: int = 16, stats=None):
    """s148: block online softmax, one pass over each KV row per head."""
    if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
        raise ValueError("block must be a positive int")
    nq, nkv, d, ctx, group = _dims(q, k_heads, v_heads)
    st = stats if stats is not None else AttnStats()
    outs = []
    for j in range(nq):
        kv = j // group
        k = k_heads[kv]
        v = v_heads[kv]
        qj = q[j]
        m = -math.inf
        l = 0.0
        acc = [0.0] * d
        for b0 in range(0, ctx, block):
            b1 = min(ctx, b0 + block)
            nb = b1 - b0
            st.note_scratch(2 * nb)  # scores(nb) + weights(nb)
            scores = []
            for off in range(nb):
                ks = k[b0 + off]
                st.k_row_loads += 1
                dot = 0.0
                for i in range(d):
                    dot += qj[i] * ks[i]
                scores.append(dot * scale)
                st.score_writes += 1
            m_new = m
            for sc in scores:
                if sc > m_new:
                    m_new = sc
            if m_new > m:
                if m == -math.inf:
                    alpha = 0.0
                else:
                    alpha = math.exp(m - m_new)
                    st.exp_calls += 1
                l *= alpha
                for i in range(d):
                    acc[i] *= alpha
                m = m_new
                st.rescale_events += 1
                st.rescale_ops += d + 1
            weights = []
            for sc in scores:
                w = math.exp(sc - m)
                st.exp_calls += 1
                weights.append(w)
                l += w
            for off in range(nb):
                p = weights[off]
                vs = v[b0 + off]
                st.v_row_loads += 1
                for i in range(d):
                    acc[i] += p * vs[i]
        inv = 1.0 / l
        outs.append([x * inv for x in acc])
    return outs, st


def attn_decode_gqa_shared(q, k_heads, v_heads, scale: float, block: int = 16, stats=None):
    """s151: one K/V block load per KV head, shared over q heads in its group.

    Per-head arithmetic is kept identical to attn_decode_online (same score
    dot order, same rescale, same weight order, same V accumulate order), so
    the two produce bit-identical outputs in Python float64.
    """
    if not isinstance(block, int) or isinstance(block, bool) or block <= 0:
        raise ValueError("block must be a positive int")
    nq, nkv, d, ctx, group = _dims(q, k_heads, v_heads)
    st = stats if stats is not None else AttnStats()
    m = [-math.inf] * nq
    l = [0.0] * nq
    acc = [[0.0] * d for _ in range(nq)]
    for kv in range(nkv):
        heads = list(range(kv * group, (kv + 1) * group))
        k = k_heads[kv]
        v = v_heads[kv]
        for b0 in range(0, ctx, block):
            b1 = min(ctx, b0 + block)
            nb = b1 - b0
            st.note_scratch(2 * group * nb)  # scores + weights for group heads
            # one load of nb K rows for the whole group
            st.k_row_loads += nb
            kblock = k[b0:b1]
            scores_by_head = []
            for j in heads:
                qj = q[j]
                scores = []
                for off in range(nb):
                    ks = kblock[off]
                    dot = 0.0
                    for i in range(d):
                        dot += qj[i] * ks[i]
                    scores.append(dot * scale)
                    st.score_writes += 1
                scores_by_head.append(scores)
            for hi, j in enumerate(heads):
                scores = scores_by_head[hi]
                m_new = m[j]
                for sc in scores:
                    if sc > m_new:
                        m_new = sc
                if m_new > m[j]:
                    if m[j] == -math.inf:
                        alpha = 0.0
                    else:
                        alpha = math.exp(m[j] - m_new)
                        st.exp_calls += 1
                    l[j] *= alpha
                    accj = acc[j]
                    for i in range(d):
                        accj[i] *= alpha
                    m[j] = m_new
                    st.rescale_events += 1
                    st.rescale_ops += d + 1
            weights_by_head = []
            for hi, j in enumerate(heads):
                ws = []
                for sc in scores_by_head[hi]:
                    w = math.exp(sc - m[j])
                    st.exp_calls += 1
                    ws.append(w)
                    l[j] += w
                weights_by_head.append(ws)
            for off in range(nb):
                vs = v[b0 + off]
                st.v_row_loads += 1
                for hi, j in enumerate(heads):
                    p = weights_by_head[hi][off]
                    accj = acc[j]
                    for i in range(d):
                        accj[i] += p * vs[i]
    outs = []
    for j in range(nq):
        inv = 1.0 / l[j]
        outs.append([x * inv for x in acc[j]])
    return outs, st


# ------------------------------------------------------------ traffic model
@dataclass(frozen=True)
class Traffic:
    layers: int
    nq: int
    nkv: int
    d: int
    ctx: int
    elem_bytes: int
    block: int
    kv_per_token_bytes: int
    kv_bytes_per_head_pos: int
    kv_read_naive_bytes: int
    kv_read_shared_bytes: int
    scratch_naive_bytes: int
    scratch_online_bytes: int
    scratch_shared_bytes: int

    @property
    def kv_load_ratio(self) -> int:
        return self.kv_read_naive_bytes // self.kv_read_shared_bytes


def traffic_model(
    nq: int, nkv: int, d: int, layers: int, ctx: int,
    elem_bytes: int = 4, block: int = 16,
) -> Traffic:
    """Analytic K/V bytes read per decode token + peak scratch bytes.

    kv_read = layers * (nq or nkv) * ctx * 2(K,V) * d * elem_bytes.
    Cache storage per token is independent of sharing:
    layers * 2 * nkv * d * elem_bytes.
    Scratch bytes count the live score/weight buffers for one head pass
    (floats x 4 bytes): naive 2*ctx, online 2*block, shared 2*group*block.
    """
    for name, v in (("nq", nq), ("nkv", nkv), ("d", d), ("layers", layers),
                    ("ctx", ctx), ("block", block)):
        if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
            raise ValueError(f"{name} must be a positive int")
    if nq % nkv != 0:
        raise ValueError("nq must be a multiple of nkv")
    if elem_bytes not in (1, 2, 4):
        raise ValueError("elem_bytes must be 1, 2, or 4")
    group = nq // nkv
    per_head_pos = 2 * d * elem_bytes
    return Traffic(
        layers=layers, nq=nq, nkv=nkv, d=d, ctx=ctx,
        elem_bytes=elem_bytes, block=block,
        kv_per_token_bytes=layers * 2 * nkv * d * elem_bytes,
        kv_bytes_per_head_pos=per_head_pos,
        kv_read_naive_bytes=layers * nq * ctx * per_head_pos,
        kv_read_shared_bytes=layers * nkv * ctx * per_head_pos,
        scratch_naive_bytes=2 * ctx * 4,
        scratch_online_bytes=2 * block * 4,
        scratch_shared_bytes=2 * group * block * 4,
    )


# ------------------------------------------------------------------ helpers
def max_abs_diff(a, b) -> float:
    if len(a) != len(b):
        raise ValueError("shape mismatch")
    mx = 0.0
    for ra, rb in zip(a, b):
        if len(ra) != len(rb):
            raise ValueError("row shape mismatch")
        for x, y in zip(ra, rb):
            d = abs(x - y)
            if d > mx:
                mx = d
    return mx


def output_checksum(outs, dec: int = 6) -> float:
    total = 0.0
    k = 1
    for row in outs:
        for x in row:
            total += k * round(x, dec)
            k += 1
    return total


def golden_lines() -> list[str]:
    q, k, v = make_inputs(4, 2, 8, 6, seed=123)
    scale = 1.0 / math.sqrt(8)
    naive, _ = attn_decode_naive(q, k, v, scale)
    online, _ = attn_decode_online(q, k, v, scale, block=2)
    shared, st = attn_decode_gqa_shared(q, k, v, scale, block=2)
    lines = [
        f"case nq=4 nkv=2 d=8 ctx=6 block=2 scale={scale:.17g} seed=123",
        f"naive checksum={output_checksum(naive):.6f}",
        f"online checksum={output_checksum(online):.6f} max_abs_vs_naive={max_abs_diff(naive, online):.3e}",
        f"shared checksum={output_checksum(shared):.6f} max_abs_vs_online={max_abs_diff(online, shared):.3e}",
        f"loads naive={4 * 6} shared={2 * 6} exp_online=shared={st.exp_calls}",
    ]
    return lines


def main() -> None:
    print("Qwen3-0.6B attention traffic table (MiB read per decode token, all 28 layers):")
    print("ctx  naive-f32 shared-f32 naive-f16 shared-f16")
    for ctx in (16, 64, 128, 256, 512, 1024, 2048):
        t32 = traffic_model(**QWEN3_06B, ctx=ctx, elem_bytes=4)
        t16 = traffic_model(**QWEN3_06B, ctx=ctx, elem_bytes=2)
        mib = lambda n: n / (1024 * 1024)
        print(f"{ctx:4d} {mib(t32.kv_read_naive_bytes):9.1f} {mib(t32.kv_read_shared_bytes):10.1f} "
              f"{mib(t16.kv_read_naive_bytes):9.1f} {mib(t16.kv_read_shared_bytes):10.1f}")
    print(f"weights quant read/token = {QWEN3_QUANT_WEIGHT_BYTES} B "
          f"({QWEN3_QUANT_WEIGHT_BYTES / (1024 * 1024):.1f} MiB)")
    print("\n".join(golden_lines()))


if __name__ == "__main__":
    main()
