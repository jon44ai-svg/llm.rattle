#!/usr/bin/env python3
"""s849 C6 ctx scaling bench, synthetic scaled widths, stdlib.
Labelled [VM host t1 contended]; median reps; no ggml ratio, no
speed claim -- shape of scaling only (selection O(ctx/ratio),
attention O(top_k), delta step O(1) in ctx)."""
import math
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import longctx as lc  # noqa: E402

SEED = 849


def host():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def timed(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else -1
    print(f"[VM {host()} t1 contended loadavg1={load:.2f}] synthetic "
          f"scaled widths idx {lc.IDX_H}x{lc.IDX_D} ratio={lc.RATIO} "
          f"top_k={lc.TOP_K} delta nv={lc.NV} sd={lc.SD}")
    sel, attn = {}, {}
    for ctx in (8192, 32768, 131072):
        pooled = lc.build_pooled_incremental(ctx, SEED + ctx, 8192)
        qheads = lc.query_heads(SEED + ctx)
        reps = 5 if ctx < 131072 else 3
        sel[ctx] = timed(lambda: lc.select_cells(pooled, ctx, qheads,
                                                 ctx - 1), reps)
        cells, _ = lc.select_cells(pooled, ctx, qheads, ctx - 1)
        # attention over selected cells, d=32 scaled, 1 kv head
        import random
        rng = random.Random(SEED)
        qa = [rng.gauss(0.0, 1.0) for _ in range(32)]
        keys = {t: [rng.gauss(0.0, 1.0) for _ in range(32)]
                for t in cells}

        def attend():
            scores = [sum(a * b for a, b in zip(qa, keys[t])) / math.sqrt(32)
                      for t in cells]
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            return sum(exps)
        attn[ctx] = timed(attend, reps)
        print(f"ctx={ctx}: select={sel[ctx] * 1e3:.1f} ms "
              f"attn_selected({len(cells)})={attn[ctx] * 1e3:.2f} ms")
        del pooled, keys
    inputs = list(lc.delta_inputs(1000, SEED))

    def delta1000():
        net = lc.DeltaNet(True)
        for k, q, v, d, b in inputs:
            net.step(k, q, v, d, b)
    dt = timed(delta1000, 3)
    print(f"delta-net 1000 steps={dt * 1e3:.1f} ms "
          f"({dt:.4f} ms/step, ctx-independent)")
    print(f"ratios 128k/8k: select={sel[131072] / sel[8192]:.2f}x "
          f"(16x ctx) attn={attn[131072] / attn[8192]:.2f}x")


if __name__ == "__main__":
    main()
