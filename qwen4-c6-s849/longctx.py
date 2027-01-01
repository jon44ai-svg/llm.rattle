#!/usr/bin/env python3
"""s849 C6 long-context synthetic semantics + accounting.

Mirrors engine-qwen4/oracle.py: qsa_selection (pooled RMSNorm(mean
raw indexer keys) NEOX-RoPE at block first pos; q RMSNorm+RoPE at
query pos; score sum_h relu(q_h.pooled)/sqrt(idx_d); keep top
top_k/ratio blocks, ties lower block first, plus incomplete tail)
and the gated delta-net state update (S = decay*S + k (x) delta,
delta = beta*(v - decay*S^T k), out = S^T q / sqrt(sd)).

Scaled widths (idx_d 16 vs real 128, sd 16 vs real 128) at real
ctx counts / ratio / top_k: selection pressure is the real one.
Stdlib only. Synthetic only: no real-model claim.
"""
import math
import random
import struct
from operator import mul

RATIO = 4            # real compress ratio
TOP_K = 2048         # real indexer top_k (cells)
IDX_H = 4            # real indexer heads
IDX_D = 16           # scaled (real 128)
ROPE_DIM = 16        # scaled with idx_d (real 64 of 128)
THETA = 1e7          # real rope freq_base
EPS = 1e-6
CTX_MAX = 1048576    # real context_length metadata


class Reject(Exception):
    """Named reject instead of OOM / silent truncation."""


def rmsnorm(x):
    s = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + EPS)
    return [v * s for v in x]


def rope(x, pos, inverse=False):
    out = list(x)
    half = ROPE_DIM // 2
    for i in range(half):
        ang = pos * THETA ** (-2.0 * i / ROPE_DIM)
        if inverse:
            ang = -ang
        ca, sa = math.cos(ang), math.sin(ang)
        a, b = x[i], x[i + half]
        out[i] = a * ca - b * sa
        out[i + half] = a * sa + b * ca
    return out


def validate_ctx(ctx, top_k=TOP_K, ratio=RATIO):
    if ctx <= 0:
        raise Reject(f"ctx_nonpositive: ctx={ctx}")
    if ctx > CTX_MAX:
        raise Reject(f"ctx_exceeds_context_length: ctx={ctx} > {CTX_MAX}")
    if ratio <= 1:
        raise Reject(f"compress_ratio_invalid: ratio={ratio}")
    if top_k % ratio != 0:
        raise Reject(f"top_k_not_divisible_by_ratio: {top_k}%{ratio}")


def raw_key_stream(ctx, seed, needle_block=None, needle_raw=None):
    """Deterministic distractor raw indexer keys, token by token.

    needle_block: block index whose RATIO raw keys are replaced by
    needle_raw (constructed in pooled/RoPE space, see needle_raw_for).
    """
    rng = random.Random(seed)
    for t in range(ctx):
        if needle_block is not None and t // RATIO == needle_block:
            # still advance rng so distractors after needle match base
            for _ in range(IDX_D):
                rng.gauss(0.0, 1.0)
            yield list(needle_raw)
        else:
            yield [rng.gauss(0.0, 1.0) for _ in range(IDX_D)]


def query_heads(seed):
    rng = random.Random(seed ^ 0x5EED)
    return [[rng.gauss(0.0, 1.0) for _ in range(IDX_D)]
            for _ in range(IDX_H)]


def needle_raw_for(q_raw_heads, query_pos, block, sign=+1.0):
    """Raw key whose pooled form aligns (sign=+1) / anti-aligns (-1)
    with every query head: pooled direction = sign * sum_h q_h in
    RoPE space at query_pos, inverse-RoPEd to block first pos.
    RMSNorm is scale-invariant, so direction is all that matters.
    This is a synthetic planted key (a key the indexer matches),
    not a claim about real token keys."""
    q = [rope(rmsnorm(h), query_pos) for h in q_raw_heads]
    pooled_dir = [sign * sum(q[h][i] for h in range(IDX_H))
                  for i in range(IDX_D)]
    return rope(pooled_dir, block * RATIO, inverse=True)


def pooled_of_block(raw_block, block):
    mean = [sum(raw_block[m][i] for m in range(RATIO)) / RATIO
            for i in range(IDX_D)]
    return rope(rmsnorm(mean), block * RATIO)


def build_pooled_incremental(ctx, seed, chunk, needle_block=None,
                             needle_raw=None):
    """Chunked-prefill path: consume raw stream in chunks, emit a
    pooled block when it completes (possibly mid-chunk)."""
    validate_ctx(ctx)
    pooled = []
    block_raw = []
    stream = raw_key_stream(ctx, seed, needle_block, needle_raw)
    done = 0
    while done < ctx:
        take = min(chunk, ctx - done)
        for _ in range(take):
            block_raw.append(next(stream))
            if len(block_raw) == RATIO:
                pooled.append(pooled_of_block(block_raw, len(pooled)))
                block_raw = []
        done += take
    return pooled


def build_pooled_bruteforce(ctx, seed, needle_block=None,
                            needle_raw=None):
    """Independent path: materialise per-block raw lists first."""
    validate_ctx(ctx)
    raw = list(raw_key_stream(ctx, seed, needle_block, needle_raw))
    return [pooled_of_block(raw[b * RATIO:(b + 1) * RATIO], b)
            for b in range(ctx // RATIO)]


def select_cells(pooled, ctx, q_raw_heads, query_pos):
    """Oracle qsa_selection on prebuilt pooled blocks."""
    n_blocks = ctx // RATIO
    tail = list(range(n_blocks * RATIO, ctx))
    if n_blocks == 0:
        return tail, []
    q = [rope(rmsnorm(h), query_pos) for h in q_raw_heads]
    inv = 1.0 / math.sqrt(IDX_D)
    scores = []
    for b in range(n_blocks):
        p = pooled[b]
        s = 0.0
        for qh in q:
            d = sum(map(mul, qh, p))
            if d > 0.0:
                s += d
        scores.append(s * inv)
    n_top = min(n_blocks, TOP_K // RATIO)
    top = sorted(range(n_blocks), key=lambda b: (-scores[b], b))[:n_top]
    cells = sorted([b * RATIO + m for b in top for m in range(RATIO)]
                   + tail)
    return cells, scores


# ---- gated delta-net (scaled: nv=4, sd=16; real 32/128) ----
NV, SD = 4, 16


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


class DeltaNet:
    """State S_T[h][j][i] = S[h][i][j] (row = output dim j)."""

    def __init__(self, round_f32=False):
        self.round = round_f32
        self.S = [[[0.0] * SD for _ in range(SD)] for _ in range(NV)]

    def step(self, k, q, v, decay, beta):
        out = []
        for h in range(NV):
            kh, vh = k[h], v[h]
            rows = self.S[h]
            # delta_j = beta*(v_j - decay * sum_i S[i][j] k_i)
            delta = [beta * (vh[j] - decay * sum(map(mul, rows[j], kh)))
                     for j in range(SD)]
            for j in range(SD):
                dj = delta[j]
                row = [decay * rows[j][i] + kh[i] * dj
                       for i in range(SD)]
                if self.round:
                    row = [f32(x) for x in row]
                rows[j] = row
            out.extend(sum(map(mul, rows[j], q[h])) / math.sqrt(SD)
                       for j in range(SD))
        return out

    def norm(self):
        return math.sqrt(sum(x * x for h in self.S for r in h for x in r))

    def checkpoint(self):
        flat = [x for h in self.S for r in h for x in r]
        return struct.pack(f"<{len(flat)}f", *flat)

    def restore(self, blob):
        flat = struct.unpack(f"<{NV * SD * SD}f", blob)
        it = iter(flat)
        self.S = [[[next(it) for _ in range(SD)] for _ in range(SD)]
                  for _ in range(NV)]


def delta_inputs(steps, seed):
    """Teacher-forced synthetic stream: unit k/q, v, decay, beta."""
    rng = random.Random(seed)
    for _ in range(steps):
        def unit():
            v = [rng.gauss(0.0, 1.0) for _ in range(SD)]
            n = math.sqrt(sum(x * x for x in v))
            return [x / n for x in v]
        k = [unit() for _ in range(NV)]
        q = [unit() for _ in range(NV)]
        v = [[rng.gauss(0.0, 0.5) for _ in range(SD)] for _ in range(NV)]
        decay = 0.95 + 0.049 * rng.random()      # (0.95, 0.999)
        beta = 1.0 / (1.0 + math.exp(-rng.gauss(0.0, 1.0)))
        yield k, q, v, decay, beta


# ---- real-geometry memory accounting ----
REAL = dict(layers=40, full=10, recurrent=30, nkv=2, d=256,
            idx_d=128, ratio=4, nv=32, sd=128, nk=16, conv_k=4)


def memory_model(ctx, kv_bytes=2, idx_bytes=4, state_bytes=4):
    """Bytes by component at real geometry (oracle new_state shapes:
    full layer caches K, V, idx_raw per token; recurrent layer holds
    S nv x sd x sd + conv window (conv_k-1) x conv_dim)."""
    validate_ctx(ctx)
    r = REAL
    kv = r["full"] * ctx * 2 * r["nkv"] * r["d"] * kv_bytes
    idx_raw = r["full"] * ctx * r["idx_d"] * idx_bytes
    pooled = r["full"] * (ctx // r["ratio"]) * r["idx_d"] * idx_bytes
    state = r["recurrent"] * r["nv"] * r["sd"] * r["sd"] * state_bytes
    conv_dim = 2 * r["nk"] * r["sd"] + r["nv"] * r["sd"]
    conv = (r["recurrent"] * (r["conv_k"] - 1) * conv_dim
            * state_bytes)
    total = kv + idx_raw + pooled + state + conv
    return dict(ctx=ctx, kv=kv, idx_raw=idx_raw, pooled=pooled,
                delta_state=state, conv=conv, total=total)


def check_budget(ctx, cap_bytes, **kw):
    m = memory_model(ctx, **kw)
    if m["total"] > cap_bytes:
        raise Reject(
            f"memory_budget_exceeded: ctx={ctx} needs {m['total']} B "
            f"(kv={m['kv']} idx_raw={m['idx_raw']} "
            f"pooled={m['pooled']} state={m['delta_state']}) "
            f"> cap {cap_bytes} B")
    return m
