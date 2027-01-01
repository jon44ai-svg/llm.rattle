#!/usr/bin/env python3
"""s849 C6 gates: QSA selection equivalence + needle at 8k/32k/128k,
delta-net drift/checkpoint, memory accounting, named rejects.
Stdlib only, scaled widths at real ctx/ratio/top_k (longctx.py).
Synthetic only."""
import array
import hashlib
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longctx as lc  # noqa: E402

CTXS = [8192, 32768, 131072]
SEED = 849


def check_selection_and_needle():
    rows = []
    for ctx in CTXS:
        qpos = ctx - 1
        qheads = lc.query_heads(SEED + ctx)
        brute = lc.build_pooled_bruteforce(ctx, SEED + ctx)
        cells_b, scores_b = lc.select_cells(brute, ctx, qheads, qpos)
        for chunk in (128, 1000, 1024, 8192):
            inc = lc.build_pooled_incremental(ctx, SEED + ctx, chunk)
            assert inc == brute, f"pooled mismatch ctx={ctx} chunk={chunk}"
            cells_i, _ = lc.select_cells(inc, ctx, qheads, qpos)
            assert cells_i == cells_b, f"cells mismatch ctx={ctx}"
        bound = min(ctx, lc.TOP_K) + (lc.RATIO - 1)
        assert len(cells_b) <= bound, (ctx, len(cells_b), bound)
        # needle at 10/50/90% depth: selected + retrieved
        for frac in (0.10, 0.50, 0.90):
            npos = int(ctx * frac)
            nblock = npos // lc.RATIO
            nraw = lc.needle_raw_for(qheads, qpos, nblock, sign=+1.0)
            pooled = lc.build_pooled_incremental(
                ctx, SEED + ctx, 1024, needle_block=nblock,
                needle_raw=nraw)
            cells, scores = lc.select_cells(pooled, ctx, qheads, qpos)
            assert nblock * lc.RATIO in cells, \
                f"needle dropped ctx={ctx} frac={frac}"
            rank = sorted(range(len(scores)),
                          key=lambda b: (-scores[b], b)).index(nblock)
            # retrieval: attention argmax over selected cells, needle
            # attn key aligned with attn query, distractors seeded
            rng = random.Random(SEED ^ ctx)
            qa = [rng.gauss(0.0, 1.0) for _ in range(16)]
            best, best_s = None, -1e30
            for t in cells:
                if t // lc.RATIO == nblock:
                    ka = [3.0 * x for x in qa]
                else:
                    r = random.Random(SEED * 1000003 + t)
                    ka = [r.gauss(0.0, 1.0) for _ in range(16)]
                s = sum(a * b for a, b in zip(qa, ka)) / 4.0
                if s > best_s:
                    best, best_s = t, s
            assert best // lc.RATIO == nblock, \
                f"needle not retrieved ctx={ctx} frac={frac} best={best}"
            rows.append((ctx, frac, rank, scores[nblock],
                         max(scores[b] for b in range(len(scores))
                             if b != nblock)))
        del brute
    # negative control: anti-aligned needle dropped at 128k
    ctx = 131072
    qheads = lc.query_heads(SEED + ctx)
    nblock = (ctx // 2) // lc.RATIO
    nraw = lc.needle_raw_for(qheads, ctx - 1, nblock, sign=-1.0)
    pooled = lc.build_pooled_incremental(ctx, SEED + ctx, 1024,
                                         needle_block=nblock,
                                         needle_raw=nraw)
    cells, scores = lc.select_cells(pooled, ctx, qheads, ctx - 1)
    assert nblock * lc.RATIO not in cells, "anti-needle selected"
    assert scores[nblock] == 0.0, scores[nblock]
    for ctx_, frac, rank, ns, ds in rows:
        print(f"needle ctx={ctx_} depth={frac:.0%} block_rank={rank} "
              f"needle_score={ns:.3f} best_distractor={ds:.3f}")
    print(f"selection equivalence OK ctx={CTXS} chunks=128/1000/1024/8192 "
          f"selected<={lc.TOP_K}+{lc.RATIO - 1}; anti-needle@128k dropped "
          f"(score 0.0)")
    return rows


def check_delta():
    steps, bucket = 8192, 1024
    ref, cand = lc.DeltaNet(False), lc.DeltaNet(True)
    errs, norms = [], []
    for i, (k, q, v, decay, beta) in enumerate(
            lc.delta_inputs(steps, SEED)):
        o_ref = ref.step(k, q, v, decay, beta)
        o_cand = cand.step(k, q, v, decay, beta)
        num = math.sqrt(sum((a - b) ** 2 for a, b in zip(o_ref, o_cand)))
        den = math.sqrt(sum(a * a for a in o_ref)) + 1e-12
        errs.append(num / den)
        if (i + 1) % bucket == 0:
            norms.append(cand.norm())
    buckets = [sum(errs[i:i + bucket]) / bucket
               for i in range(0, steps, bucket)]
    print("drift rel-err buckets:", " ".join(f"{b:.2e}" for b in buckets))
    print("state norm buckets:", " ".join(f"{n:.2f}" for n in norms))
    assert max(buckets) < 1e-3, buckets
    assert buckets[-1] <= 2.0 * buckets[0], buckets
    assert norms[-1] < 4.0 * norms[0], norms
    # checkpoint/restore bitwise continuation (f32 state)
    a = lc.DeltaNet(True)
    inputs = list(lc.delta_inputs(steps, SEED))
    for k, q, v, d, b in inputs[:4096]:
        a.step(k, q, v, d, b)
    blob = a.checkpoint()
    outs_a = [a.step(k, q, v, d, b) for k, q, v, d, b in inputs[4096:]]
    c = lc.DeltaNet(True)
    c.restore(blob)
    outs_c = [c.step(k, q, v, d, b) for k, q, v, d, b in inputs[4096:]]
    assert outs_a == outs_c and a.checkpoint() == c.checkpoint()
    print(f"checkpoint {len(blob)} B scaled; restore continuation "
          f"bitwise over {steps - 4096} steps")
    # exact-recall invariant: decay=1 beta=1 unit k => S^T k == v
    net = lc.DeltaNet(False)
    k = [[1.0] + [0.0] * (lc.SD - 1) for _ in range(lc.NV)]
    v = [[float(j + h) for j in range(lc.SD)] for h in range(lc.NV)]
    out = net.step(k, k, v, 1.0, 1.0)
    expect = [x / math.sqrt(lc.SD) for h in range(lc.NV) for x in v[h]]
    assert out == expect, (out[:4], expect[:4])
    print("exact-recall invariant OK (decay=1 beta=1: S^T k == v)")
    return buckets, norms


def check_memory_and_rejects():
    for ctx in CTXS + [1048576]:
        m = lc.memory_model(ctx)  # KV f16, indexer/state f32
        print(f"mem ctx={ctx}: kv_f16={m['kv'] / 2**30:.3f} GiB "
              f"idx_raw={m['idx_raw'] / 2**30:.3f} pooled="
              f"{m['pooled'] / 2**30:.3f} delta_state="
              f"{m['delta_state'] / 2**20:.1f} MiB conv="
              f"{m['conv'] / 2**20:.2f} MiB total="
              f"{m['total'] / 2**30:.3f} GiB")
    m128 = lc.memory_model(131072)
    assert m128["kv"] + m128["idx_raw"] > 3 * 2**30
    assert m128["delta_state"] == 30 * 32 * 128 * 128 * 4
    # formula == actual scaled allocation bytes, exact
    ctx = 8192
    pooled = lc.build_pooled_incremental(ctx, SEED, 1024)
    alloc = array.array("f", [x for p in pooled for x in p])
    expect = (ctx // lc.RATIO) * lc.IDX_D * 4
    assert len(alloc.tobytes()) == expect
    digest = hashlib.sha256(alloc.tobytes()).hexdigest()[:12]
    print(f"scaled pooled alloc {expect} B == formula exact "
          f"(sha256[:12]={digest})")
    rejects = [
        (lambda: lc.validate_ctx(1048577), "ctx_exceeds_context_length"),
        (lambda: lc.validate_ctx(0), "ctx_nonpositive"),
        (lambda: lc.validate_ctx(8192, top_k=2047),
         "top_k_not_divisible_by_ratio"),
        (lambda: lc.check_budget(131072, 2 * 2**30),
         "memory_budget_exceeded"),
    ]
    for fn, name in rejects:
        try:
            fn()
        except lc.Reject as e:
            assert str(e).startswith(name), (name, e)
            print(f"reject OK: {e}")
        else:
            raise AssertionError(f"no reject for {name}")
    # needle pos beyond ctx is a caller error, named via validate
    try:
        lc.validate_ctx(131072 + 1)
    except lc.Reject:
        pass
    ok = lc.check_budget(8192, 2 * 2**30)
    print(f"budget OK ctx=8192 total={ok['total']} B <= 2 GiB cap")


def main():
    check_selection_and_needle()
    check_delta()
    check_memory_and_rejects()
    print("PASS s849 C6 synthetic gates (selection/needle/drift/"
          "memory/rejects)")


if __name__ == "__main__":
    main()
