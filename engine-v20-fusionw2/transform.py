#!/usr/bin/env python3
"""fusion-w2 candidate transform: shipped engine-v20-vnni
engine.rt -> exact fusions s587/s607 (s606 priced-null, untouched). Anchor-asserted;
run once on a fresh copy. See ../perf-fusion-w2/*/README.md
for hypotheses (written before any run)."""
import re

s = open("engine.rt").read()

def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)

# ---- s587a: vectorized finite guard in quantize_block ----
sub("""    // P0 #1 H, finite half: per element, since a NaN never
    // wins the SIMD amax below and would void AllQ8 silently.
    let mut gj = 0;
    while gj < 256 {
        guard_finite(x[gj], "quantize_block activation");
        gj += 1;
    }""",
"""    // P0 #1 H, finite half: per element, since a NaN never
    // wins the SIMD amax below and would void AllQ8 silently.
    // s587: same predicate x*0==0, vectorized (f32x8 bitmask);
    // accepts exactly the finite set, same fail message.
    let mut gj = 0;
    while gj < 256 {
        let bits = (Simd::<f32, 8>::from_slice(&x[gj..gj + 8])
            * Simd::<f32, 8>::splat(0.0))
        .simd_eq(Simd::<f32, 8>::splat(0.0))
        .to_bitmask();
        if bits != 255 {
            fail(format!(
                "guard: quantize_block activation not finite"));
        }
        gj += 8;
    }""")

# ---- s587b: prefill norm-quant fuse ----
# Insert rmsnorm_quant_repack after quantize_repack (anchor:
# transpose8_tile doc). Per token: rmsnorm_into into hn_c row
# (identical values), then quantize+scatter that token now;
# pad lanes zero. Scatter indices identical to quantize_repack.
sub("""/// One 8x8 tile:""",
"""/// s587 prefill norm-quant fuse: rmsnorm each token into
/// hn_c (identical values/order as the chunk rmsnorm loop)
/// and quantize+scatter it into ActsT immediately, instead
/// of re-reading the whole hn_c chunk in quantize_repack.
/// Pad lanes t>=n zero-acts, scatter identical.
fn rmsnorm_quant_repack(xc: &[f32], w: &[f32],
                        hn_c: &mut [f32], n: usize,
                        t_count: usize, cols: usize,
                        eps: f32, at: &mut ActsT,
                        stats: &mut QuantStats) {
    assert!(cols % 256 == 0);
    let blocks = cols / 256;
    let t0 = Instant::now();
    let mut tmp = q8k_zero();
    let mut t = 0;
    while t < t_count {
        if t < n {
            rmsnorm_into(&xc[t * cols..(t + 1) * cols], w,
                         &mut hn_c[t * cols..(t + 1) * cols],
                         cols, eps);
        }
        let mut b = 0;
        while b < blocks {
            if t < n {
                quantize_block(
                    &hn_c[t * cols + b * 256
                          ..t * cols + (b + 1) * 256],
                    &mut tmp);
            } else {
                tmp = q8k_zero();
            }
            at.d[b * t_count + t] = tmp.d;
            let mut j = 0;
            while j < 16 {
                at.bsums[(b * 16 + j) * t_count + t] =
                    tmp.bsums[j];
                j += 1;
            }
            let mut i = 0;
            while i < 256 {
                at.qs[(b * 256 + i) * t_count + t] = tmp.qs[i];
                i += 1;
            }
            b += 1;
        }
        t += 1;
    }
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}

/// One 8x8 tile:""")

# rmsnorm_into is defined after quantize_repack; Rattle fn
# order should not matter (whole-crate bodies). Call sites:
for norm in ["attn_norm", "ffn_norm"]:
    sub(f"""                t = 0;
                while t < n {{
                    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.{norm},
                                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
                    t += 1;
                }}
                quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);""",
f"""                rmsnorm_quant_repack(&xc, &lw.{norm}, &mut hn_c,
                                     n, t_count, h, cfg.eps,
                                     &mut at, &mut qstats);""")

# ---- s607: fuse denom divide into weighted-V loop ----
# 6 sites (f32+f16 x decode-simd/head-prefill/prefill-pair).
pat_single = re.compile(
    r"(?P<i>[ ]*)s = 0;\n"
    r"(?P=i)while s <= pos \{\n"
    r"(?P=i)    probs\[s\] = probs\[s\] / denom;\n"
    r"(?P=i)    s \+= 1;\n"
    r"(?P=i)\}\n")
s, n1 = pat_single.subn("", s)
assert n1 == 4, n1
pat_pair = re.compile(
    r"(?P<i>[ ]*)s = 0;\n"
    r"(?P=i)while s <= pos \{\n"
    r"(?P=i)    probs\[s\] = probs\[s\] / denom;\n"
    r"(?P=i)    probs_b\[s\] = probs_b\[s\] / denom_b;\n"
    r"(?P=i)    s \+= 1;\n"
    r"(?P=i)\}\n")
s, n2 = pat_pair.subn("", s)
assert n2 == 2, n2
# splats now divide (same f32 division as the deleted pass;
# probs scratch is overwritten by the next exp loop).
assert s.count("splat(probs[s]);") == 6  # 4 single + 2 pair pa
s = s.replace("splat(probs[s]);", "splat(probs[s] / denom);")
assert s.count("splat(probs_b[s]);") == 2
s = s.replace("splat(probs_b[s]);", "splat(probs_b[s] / denom_b);")

open("engine.rt", "w").write(s)
print("transform ok: denom single", n1, "pair", n2)
