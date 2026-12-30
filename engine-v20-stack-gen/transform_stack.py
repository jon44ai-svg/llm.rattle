#!/usr/bin/env python3
"""s701 stack: derive engine.rt = s709 diet2 transform of shipped engine-v20-residue (B-tile half is vnni_prefill.c from engine-v20-btile).
Exact forms only (see README). Anchor-asserted whole-function swaps."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v20-residue", "engine.rt")
s = open(SRC).read()

def rep(s, old, new, tag):
    assert s.count(old) == 1, f"{tag}: count={s.count(old)}"
    return s.replace(old, new)

def swap_fn(s, start_marker, end_marker, new_text, tag):
    i = s.index(start_marker)
    j = s.index(end_marker, i)
    assert s.count(start_marker) == 1, tag
    return s[:i] + new_text + s[j:]

# 1+2: quantize_block -> quantize_block_into core + wrapper.
# Guard fused into amax pass; arithmetic/order otherwise identical.
new_quant = '''fn quantize_block_into(x: &[f32], qs: &mut [i8],
                       bsums: &mut [i16]) -> f32 {
    assert!(x.len() == 256);
    // s709: P0 #1 finite guard fused into the amax pass.
    // NaN fails simd_eq self-check; inf fails abs>max-finite.
    // Same fail() before any output write as the scalar guard.
    let maxfin = Simd::<f32, 8>::splat(3.4028235e38f32);
    let mut a0 = Simd::<f32, 8>::splat(0.0);
    let mut a1 = Simd::<f32, 8>::splat(0.0);
    let mut a2 = Simd::<f32, 8>::splat(0.0);
    let mut a3 = Simd::<f32, 8>::splat(0.0);
    let mut j = 0;
    while j < 256 {
        let v0 = Simd::<f32, 8>::from_slice(&x[j..j + 8]);
        let v1 = Simd::<f32, 8>::from_slice(&x[j + 8..j + 16]);
        let v2 = Simd::<f32, 8>::from_slice(&x[j + 16..j + 24]);
        let v3 = Simd::<f32, 8>::from_slice(&x[j + 24..j + 32]);
        if v0.simd_eq(v0).to_bitmask() != 255
            || v1.simd_eq(v1).to_bitmask() != 255
            || v2.simd_eq(v2).to_bitmask() != 255
            || v3.simd_eq(v3).to_bitmask() != 255
            || v0.abs().simd_gt(maxfin).to_bitmask() != 0
            || v1.abs().simd_gt(maxfin).to_bitmask() != 0
            || v2.abs().simd_gt(maxfin).to_bitmask() != 0
            || v3.abs().simd_gt(maxfin).to_bitmask() != 0 {
            fail(format!("guard: quantize_block activation not finite"));
        }
        a0 = a0.simd_max(v0.abs());
        a1 = a1.simd_max(v1.abs());
        a2 = a2.simd_max(v2.abs());
        a3 = a3.simd_max(v3.abs());
        j += 32;
    }
    let av = a0.simd_max(a1).simd_max(a2.simd_max(a3)).to_array();
    let mut amax: f32 = 0.0;
    let mut k = 0;
    while k < 8 {
        if av[k] > amax {
            amax = av[k];
        }
        k += 1;
    }
    if amax == 0.0 {
        let mut i = 0;
        while i < 256 { qs[i] = 0; i += 1; }
        let mut b = 0;
        while b < 16 { bsums[b] = 0; b += 1; }
        return 0.0;
    }
    // P0 #1 H, tiny half: amax == 0 or >= 2^-121 (s174).
    if amax != 0.0 && amax < 3.7615819e-37 {
        fail(format!("guard: quantize_block amax tiny nonzero"));
    }
    let avx = Simd::<f32, 8>::splat(amax);
    let mut max: f32 = 0.0;
    let mut j = 0;
    while j < 256 {
        let bits = Simd::<f32, 8>::from_slice(&x[j..j + 8])
            .abs()
            .simd_eq(avx)
            .to_bitmask();
        if bits != 0 {
            max = x[j + bits.trailing_zeros() as usize];
            break;
        }
        j += 8;
    }
    let iscale = -127.0f32 / max;
    let iv = Simd::<f32, 8>::splat(iscale);
    let magic = Simd::<f32, 8>::splat(12582912.0f32);
    let sub = Simd::<i32, 8>::splat(12582912);
    let cap = Simd::<i32, 8>::splat(127);
    let mut j = 0;
    while j < 256 {
        let mut c = 0;
        while c < 4 {
            let at = j + c * 8;
            let a = (Simd::<f32, 8>::from_slice(&x[at..at + 8]) * iv + magic)
                .to_array();
            let v = Simd::<i32, 8>::from_array([
                a[0] as i32, a[1] as i32, a[2] as i32, a[3] as i32,
                a[4] as i32, a[5] as i32, a[6] as i32, a[7] as i32,
            ]) - sub;
            v.simd_min(cap)
                .cast::<i16>()
                .cast::<i8>()
                .copy_to_slice(&mut qs[at..at + 8]);
            c += 1;
        }
        j += 32;
    }
    let mut b = 0;
    while b < 16 {
        bsums[b] =
            Simd::<i8, 16>::from_slice(&qs[b * 16..b * 16 + 16])
                .cast::<i16>()
                .reduce_sum();
        b += 1;
    }
    1.0f32 / iscale
}

fn quantize_block(x: &[f32], out: &mut Q8K) {
    out.d = quantize_block_into(x, &mut out.qs, &mut out.bsums);
}

'''
s = swap_fn(s, "fn quantize_block(x: &[f32], out: &mut Q8K) {",
            "fn quantize_row(", new_quant, "quantize_block")

# 2: quantize_token_major direct-write
new_tm = '''fn quantize_token_major(x: &[f32], n: usize, t_count: usize,
                        cols: usize, tm: &mut ActsTM,
                        stats: &mut QuantStats) {
    assert!(cols % 256 == 0);
    let blocks = cols / 256;
    let t0 = Instant::now();
    let mut t = 0;
    while t < t_count {
        let mut b = 0;
        while b < blocks {
            let dst = t * cols + b * 256;
            let bdst = (t * blocks + b) * 16;
            if t < n {
                // s709: direct contiguous write, no tmp copy.
                tm.ad[t * blocks + b] = quantize_block_into(
                    &x[t * cols + b * 256..t * cols + (b + 1) * 256],
                    &mut tm.qs[dst..dst + 256],
                    &mut tm.bsums[bdst..bdst + 16]);
            } else {
                let mut i = 0;
                while i < 256 { tm.qs[dst + i] = 0; i += 1; }
                let mut j = 0;
                while j < 16 { tm.bsums[bdst + j] = 0; j += 1; }
                tm.ad[t * blocks + b] = 0.0;
            }
            b += 1;
        }
        t += 1;
    }
    tm.cols = cols;
    tm.t_count = t_count;
    stats.ns += t0.elapsed().as_nanos();
    stats.calls += n;
    stats.blocks += n * blocks;
}

'''
s = swap_fn(s, "fn quantize_token_major(", "/// s675: would matmat_any",
            new_tm, "quantize_token_major")

# 3: prefill SiLU flat loop
old_silu = """                t = 0;
                while t < n {
                    i = 0;
                    while i < ffn {
                        let g = gate_c[t * ffn + i];
                        act_c[t * ffn + i] =
                            (g / (1.0 + (-g).exp())) * act_c[t * ffn + i];
                        i += 1;
                    }
                    t += 1;
                }"""
new_silu = """                // s709: flat SiLU, per-element arithmetic identical.
                i = 0;
                while i < n * ffn {
                    let g = gate_c[i];
                    act_c[i] = (g / (1.0 + (-g).exp())) * act_c[i];
                    i += 1;
                }"""
s = rep(s, old_silu, new_silu, "silu_flat")

# 4: rmsnorm_into SIMD output loop
old_norm = """    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    i = 0;
    while i < n {
        y[i] = x[i] * w[i] * inv;
        i += 1;
    }
}"""
new_norm = """    let inv = 1.0 / (ss / (n as f32) + eps).sqrt();
    // s709: SIMD output, lane arithmetic y=x*w*inv identical.
    let invv = Simd::<f32, 8>::splat(inv);
    i = 0;
    while i + 8 <= n {
        (Simd::<f32, 8>::from_slice(&x[i..i + 8])
            * Simd::<f32, 8>::from_slice(&w[i..i + 8]) * invv)
            .copy_to_slice(&mut y[i..i + 8]);
        i += 8;
    }
    while i < n {
        y[i] = x[i] * w[i] * inv;
        i += 1;
    }
}"""
s = rep(s, old_norm, new_norm, "rmsnorm_simd")

# 5: decode residual adds SIMD (two sites, distinct contexts)
for tag, ctx in [("resid_wo", "lw.wo"), ("resid_down", "lw.wdown")]:
    pass
old_r1 = """            matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);
            let mut i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }"""
new_r1 = """            matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);
            let mut i = 0;
            while i + 8 <= h {
                (Simd::<f32, 8>::from_slice(&x[i..i + 8])
                    + Simd::<f32, 8>::from_slice(&proj[i..i + 8]))
                    .copy_to_slice(&mut x[i..i + 8]);
                i += 8;
            }
            while i < h {
                x[i] += proj[i];
                i += 1;
            }"""
s = rep(s, old_r1, new_r1, "resid_wo")
old_r2 = """            matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
            i = 0;
            while i < h {
                x[i] += proj[i];
                i += 1;
            }"""
new_r2 = """            matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
            i = 0;
            while i + 8 <= h {
                (Simd::<f32, 8>::from_slice(&x[i..i + 8])
                    + Simd::<f32, 8>::from_slice(&proj[i..i + 8]))
                    .copy_to_slice(&mut x[i..i + 8]);
                i += 8;
            }
            while i < h {
                x[i] += proj[i];
                i += 1;
            }"""
s = rep(s, old_r2, new_r2, "resid_down")

open(os.path.join(HERE, "engine.rt"), "w").write(s)
print("engine.rt (stack) ok")
