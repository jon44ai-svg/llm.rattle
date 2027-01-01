#!/usr/bin/env python3
"""Qwen4 C7 (s850) shelf/KV sizing for Jon's 3450U, 16 GB RAM.

Pure arithmetic, stdlib only. Two state models, kept separate:
  ideal   = C6 accounting (qwen4-c6-s849): KV f16 + indexer f32,
            full layers only. 0.266/0.882/3.343 GiB @ 8k/32k/128k.
  actual  = candidate today (engine-qwen4 make_state): f32 k/v/idx
            allocated for ALL 40 layers at cap=prompt+gen tokens
            (bench cap 256, score-batch cap = max prompt).
            184,320 B/token: 1.48 GiB @8k, 5.70 GiB @32k.
Resident = dense packed 2,166,493,696 B + head 540,344,320 B
(C1 head resident) = 2,706,838,016 B (2.71 GB / 2.52 GiB).
Shelf pool (routed experts) = 18,119,393,280 B; f = shelf/pool.
RSS estimate = resident + shelf + actual-state + slack 256 MiB
(same formula as engine --rss-cap-bytes; slack is an assumption
for workspace/logits/allocator, to be replaced by Jon-run VmHWM).
"""
import argparse
import json

GIB = 1024 ** 3
RESIDENT = 2166493696 + 540344320
SHELF_POOL = 18119393280
GATHER = 12060602368  # PLE+embd, row-gathered, never resident
SLACK = 256 * 1024 ** 2
ROUTED_MB_PER_TOK = 566  # plan doc estimate, labelled crude


def ideal_state(ctx):
    # C6: kv f16 10 full layers, idx raw+pooled f32, delta state+conv
    return 26880 * ctx + 62914560 + 2949120


def actual_state(cap_tokens):
    # make_state f32, all 40 layers: (2*nkv*d + idx_d)*4 = 184320/tok
    # + s_mat 40*32*128*128*4 + conv_win 40*3*8192*4
    return 184320 * cap_tokens + 83886080 + 3932160


def estimate(shelf_bytes, cap_tokens):
    return RESIDENT + shelf_bytes + actual_state(cap_tokens) + SLACK


def max_shelf(rss_cap, cap_tokens):
    return rss_cap - RESIDENT - actual_state(cap_tokens) - SLACK


def row(ctx, rss_cap):
    ms = max_shelf(rss_cap, ctx)
    return {
        "ctx_cap_tokens": ctx,
        "ideal_state_gib": round(ideal_state(ctx) / GIB, 3),
        "actual_state_gib": round(actual_state(ctx) / GIB, 3),
        "max_shelf_gib": round(ms / GIB, 2),
        "max_shelf_frac_of_pool": round(ms / SHELF_POOL, 3),
        "est_miss_mb_per_tok_crude": round(
            ROUTED_MB_PER_TOK * max(0.0, 1 - ms / SHELF_POOL)),
        "fits_rss_cap": ms > 0,
    }


def table(ram_gib=16, rss_cap_gib=12):
    rss = int(rss_cap_gib * GIB)
    return {
        "ram_gib": ram_gib, "rss_cap_gib": rss_cap_gib,
        "resident_bytes": RESIDENT,
        "resident_gib": round(RESIDENT / GIB, 3),
        "shelf_pool_bytes": SHELF_POOL, "gather_bytes": GATHER,
        "slack_bytes": SLACK,
        "rows": [row(c, rss) for c in (256, 512, 8192, 32768, 131072)],
        "shelf_options_bench_cap256": [
            {"shelf_gib": s, "frac_of_pool": round(s * GIB / SHELF_POOL, 3),
             "rss_est_gib": round(estimate(int(s * GIB), 256) / GIB, 2)}
            for s in (4, 6, 8, 9)],
        "recommendation": {
            "bench_paris": "shelf 8 GiB, rss-cap 12 GiB, threads 4,1",
            "ctx_8k": "shelf 7 GiB, rss-cap 12 GiB",
            "ctx_32k": "shelf 3 GiB only under actual f32-all-layers "
                       "state; park 32k claim until state compaction "
                       "(full-layers-only + f16 KV = ideal column)",
            "ctx_128k": "does not fit 16 GB under actual state "
                        "(22.6 GiB state alone); ideal 3.34 GiB",
            "wsl": "set .wslconfig memory=12GB (WSL2 default cap is "
                   "50% RAM = 8 GiB, below rss cap) + swap=0 for "
                   "honest RSS; close Windows apps; model on WSL "
                   "ext4, not /mnt/c (9p pread penalty unmeasured)",
        },
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ram-gib", type=float, default=16)
    ap.add_argument("--rss-cap-gib", type=float, default=12)
    ap.add_argument("--ctx", type=int)
    ap.add_argument("--shelf-gib", type=float)
    a = ap.parse_args()
    if a.ctx and a.shelf_gib:
        est = estimate(int(a.shelf_gib * GIB), a.ctx)
        print(json.dumps({"ctx": a.ctx, "shelf_gib": a.shelf_gib,
                          "rss_est_bytes": est,
                          "rss_est_gib": round(est / GIB, 2),
                          "rss_cap_bytes": int(a.rss_cap_gib * GIB),
                          "fits": est <= a.rss_cap_gib * GIB}, indent=1))
    else:
        print(json.dumps(table(a.ram_gib, a.rss_cap_gib), indent=1))
