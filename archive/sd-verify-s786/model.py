#!/usr/bin/env python3
"""SD verify batching cost model (s786). Exact arithmetic, no fitting.

Verify k drafted tokens = batch m=k+1 rows (last accepted + drafts)
through target. Weights stream once; KV read once per row.
  c_roof(m,ctx) = (W + m*KV(ctx)) / (W + KV(ctx))     [s785 roofline]
  E[tokens/round] = (1-alpha^(k+1))/(1-alpha)          [iid acceptance]
  speedup = E / (c(m) + k*delta)   delta = draft cost/token in
                                   target-decode-step units
Defaults: Qwen3-0.6B Q4_K_M W=390,753,280 B, f32 KV 229,376 B/ctx
(s785, GGUF tensor table). c(m) can be overridden with a measured
spike curve (--c 5=2.0) to replace the roof with reality.
"""
import argparse
from fractions import Fraction as F

W_DEFAULT = 390_753_280
KV_PER_CTX_F32 = 229_376  # 28 layers x 8 kv-heads x 128 dim x 2 x 4B


def c_roof(m, ctx, W=W_DEFAULT, kv_per_ctx=KV_PER_CTX_F32):
    return F(W + m * kv_per_ctx * ctx, W + kv_per_ctx * ctx)


def c_compute(m, ctx, W=W_DEFAULT, kv_per_ctx=KV_PER_CTX_F32,
              params=0.6e9, mac_rate=51e9, bw=16.7e9):
    """max(bytes/BW, m*params/MAC-rate) normalised by decode roof time.
    Synthetic u8 spike has 1 B/MAC; Q4_K_M has ~0.65 B/MAC, so the real
    verify is more compute-bound than the spike c(m) alone suggests.
    mac_rate/bw defaults: spike-measured [VM EPYC-9D25 t1] (51 GMAC/s
    at m=5, 16.7 GB/s stream at m=1); params ~0.6G MAC/token approx."""
    t1 = (W + kv_per_ctx * ctx) / bw
    return max((W + m * kv_per_ctx * ctx) / bw, m * params / mac_rate) / t1


def expected_tokens(k, alpha):
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def speedup(k, alpha, c, delta=0.0):
    return expected_tokens(k, alpha) / (c + k * delta)


def breakeven_alpha(k, c, delta=0.0, target=1.02):
    lo, hi = 0.0, 0.999999
    if speedup(k, hi, c, delta) < target:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if speedup(k, mid, c, delta) >= target:
            hi = mid
        else:
            lo = mid
    return hi


def self_test():
    # H1 numbers, exact fractions
    assert abs(float(c_roof(2, 192)) - 1.101) < 0.001
    assert abs(float(c_roof(5, 192)) - 1.405) < 0.001
    assert abs(float(c_roof(9, 192)) - 1.810) < 0.001
    assert abs(float(c_roof(5, 512)) - 1.925) < 0.001
    assert abs(float(c_roof(5, 4096)) - 3.825) < 0.001
    assert abs(expected_tokens(4, 0.7) - 2.773) < 0.001
    assert abs(expected_tokens(4, 0.5) - 1.9375) < 1e-9
    assert breakeven_alpha(4, 3.825) is not None  # alpha->1 gives E=5
    assert speedup(4, 0.8, float(c_roof(5, 4096))) < 1.0  # H4
    assert abs(c_compute(5, 192) - 2.259) < 0.01
    assert abs(c_compute(5, 192, mac_rate=59e9) - 1.953) < 0.01
    assert abs(c_compute(2, 192) - float(c_roof(2, 192))) < 1e-9
    print("self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="192,512,4096")
    ap.add_argument("--k", default="1,2,4,8")
    ap.add_argument("--alpha", default="0.5,0.7,0.8")
    ap.add_argument("--delta", type=float, default=0.0)
    ap.add_argument("--kv-bytes", type=int, default=4, help="4=f32 2=f16")
    ap.add_argument("--c", default="", help="measured overrides m=val,...")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        raise SystemExit
    measured = {int(p.split("=")[0]): float(p.split("=")[1])
                for p in a.c.split(",") if p}
    kv = KV_PER_CTX_F32 * a.kv_bytes // 4
    for ctx in map(int, a.ctx.split(",")):
        for k in map(int, a.k.split(",")):
            m = k + 1
            c = measured.get(m, float(c_roof(m, ctx, kv_per_ctx=kv)))
            src = "measured" if m in measured else "roof"
            cells = " ".join(
                f"a={al}:E={expected_tokens(k, al):.2f},"
                f"S={speedup(k, al, c, a.delta):.3f}"
                for al in map(float, a.alpha.split(",")))
            be = breakeven_alpha(k, c, a.delta)
            print(f"ctx{ctx} k={k} m={m} c={c:.3f}({src}) {cells} "
                  f"breakeven_alpha(>=1.02)={be if be is None else round(be,3)}")
