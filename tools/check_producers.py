#!/usr/bin/env python3
"""Producer P1 memcmp gate (s233).

Extracts the actual Q8K producers from engine-v17/engine.rt --
quantize_block (reference), rmsnorm_quant_fused (decode), and
quantize_repack (prefill) -- wraps them in a deterministic harness,
and memcmps (d bits + qs + bsums, plus fused y bits and the full
transposed ActsT layout) against the unfused reference route:
rmsnorm_into + quantize_row, resp. per-token quantize_block +
manual transpose. Cases cover zero/signed-zero, amax ties (first
wins, both signs), the -127.5 -> -128 clamp edge, tiny/subnormal
and huge scales, zero/negative weights, n%256 fallback (acts must
stay untouched), and prefill tail lanes (t >= n must be zeroed).

This discharges PRODUCER-OBLIGATIONS P1 for these two producers:
bit-identity to quantize_block transfers s174's AllQ8/BsumsOf
under hypothesis H. It is a regression gate, not a proof: if a
producer stops calling quantize_block (or changes its arithmetic),
this fails before adoption.

Usage: check_producers.py emit OUT.rt   (then compile + run OUT;
CI unproved job does both). Exit 0 iff emit succeeds and every
extracted anchor is found exactly once.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "engine-v17", "engine.rt")

MARKERS = (
    "struct Q8K",
    "fn q8k_zero(",
    "fn nearest_int(",
    "fn quantize_block(",
    "fn quantize_row(",
    "struct QuantStats",
    "struct ActsT",
    "fn quantize_repack(",
    "fn rmsnorm_into(",
    "fn rmsnorm_quant_fused(",
)


def extract(src, marker):
    if src.count(marker) != 1:
        raise AssertionError(f"anchor {marker!r}: {src.count(marker)} hits")
    i = src.index(marker)
    j = src.index("{", i)
    depth = 0
    for k in range(j, len(src)):
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        if depth == 0:
            return src[i:k + 1]
    raise AssertionError(f"unbalanced braces after {marker!r}")


HARNESS = r'''
fn sentinel() -> Q8K {
    Q8K { d: f32::from_bits(0x7f7f_ffff), qs: [0x5ai8; 256],
          bsums: [0x1234i16; 16] }
}

fn same_block(a: &Q8K, b: &Q8K) -> bool {
    if a.d.to_bits() != b.d.to_bits() { return false; }
    let mut i = 0;
    while i < 256 {
        if a.qs[i] != b.qs[i] { return false; }
        i += 1;
    }
    let mut j = 0;
    while j < 16 {
        if a.bsums[j] != b.bsums[j] { return false; }
        j += 1;
    }
    true
}

// Deterministic LCG -> f32 in [-scale, scale), exact binary steps.
fn fill(x: &mut [f32], seed: u32, scale: f32) {
    let mut s = seed;
    let mut i = 0;
    while i < x.len() {
        s = s * 1664525u32 + 1013904223u32;
        let u = ((s >> 9) & 0x7fffu32) as f32; // [0, 32768)
        x[i] = (u / 16384.0f32 - 1.0f32) * scale;
        i += 1;
    }
}

fn check_fused(x: &[f32], w: &[f32], eps: f32, label: &str) {
    let n = x.len();
    let mut y_ref: Vec<f32> = Vec::new();
    let mut y_fused: Vec<f32> = Vec::new();
    let mut i = 0;
    while i < n {
        y_ref.push(0.0);
        y_fused.push(f32::from_bits(0x7f7f_ffff));
        i += 1;
    }
    rmsnorm_into(x, w, &mut y_ref, n, eps);
    let blocks = n / 256;
    let mut acts_ref: Vec<Q8K> = Vec::new();
    let mut acts_fused: Vec<Q8K> = Vec::new();
    let mut b = 0;
    while b < blocks {
        acts_ref.push(sentinel());
        acts_fused.push(sentinel());
        b += 1;
    }
    if n % 256 == 0 && blocks > 0 {
        quantize_row(&y_ref[..blocks * 256], &mut acts_ref);
    }
    let mut stats = QuantStats { ns: 0, calls: 0, blocks: 0 };
    rmsnorm_quant_fused(x, w, &mut y_fused, n, eps,
                        &mut acts_fused, &mut stats);
    i = 0;
    while i < n {
        assert!(y_fused[i].to_bits() == y_ref[i].to_bits());
        i += 1;
    }
    b = 0;
    while b < blocks {
        assert!(same_block(&acts_fused[b], &acts_ref[b]));
        b += 1;
    }
    if n % 256 == 0 {
        assert!(stats.calls == 1 && stats.blocks == blocks);
    } else {
        // Fallback: y filled, acts/stats untouched.
        assert!(stats.calls == 0 && stats.blocks == 0);
    }
    println!("ok fused {}", label);
}

fn check_repack(n: usize, t_count: usize, cols: usize,
                seed: u32, scale: f32, label: &str) {
    let blocks = cols / 256;
    let mut x: Vec<f32> = Vec::new();
    let mut i = 0;
    while i < n * cols {
        x.push(0.0);
        i += 1;
    }
    if n > 0 { fill(&mut x, seed, scale); }
    // Edge lanes: token 0 all-zero, token 1 (if any) amax tie.
    if n > 0 {
        i = 0;
        while i < cols { x[i] = 0.0; i += 1; }
    }
    if n > 1 {
        x[cols] = 3.0;
        x[cols + 1] = -3.0;
        x[cols + 2] = -3.0;
        x[cols + 3] = 1.5;
    }
    let mut at = ActsT { qs: Vec::new(), bsums: Vec::new(),
                         d: Vec::new() };
    i = 0;
    while i < cols * t_count { at.qs.push(0x5ai8); i += 1; }
    i = 0;
    while i < blocks * 16 * t_count { at.bsums.push(0x1234i16); i += 1; }
    i = 0;
    while i < blocks * t_count {
        at.d.push(f32::from_bits(0x7f7f_ffff));
        i += 1;
    }
    let mut stats = QuantStats { ns: 0, calls: 0, blocks: 0 };
    quantize_repack(&x, n, t_count, cols, &mut at, &mut stats);
    assert!(stats.calls == n && stats.blocks == n * blocks);
    let mut t = 0;
    while t < t_count {
        let mut b = 0;
        while b < blocks {
            let mut want = sentinel();
            if t < n {
                quantize_block(
                    &x[t * cols + b * 256..t * cols + (b + 1) * 256],
                    &mut want);
            } else {
                want = q8k_zero();
            }
            assert!(at.d[b * t_count + t].to_bits()
                    == want.d.to_bits());
            let mut j = 0;
            while j < 16 {
                assert!(at.bsums[(b * 16 + j) * t_count + t]
                        == want.bsums[j]);
                j += 1;
            }
            let mut k = 0;
            while k < 256 {
                assert!(at.qs[(b * 256 + k) * t_count + t]
                        == want.qs[k]);
                k += 1;
            }
            b += 1;
        }
        t += 1;
    }
    println!("ok repack {}", label);
}

fn main() {
    // ---- fused RMSNorm+quantize vs rmsnorm_into+quantize_row ----
    let mut x: Vec<f32> = Vec::new();
    let mut w: Vec<f32> = Vec::new();
    let mut i = 0;
    while i < 1024 { x.push(0.0); w.push(1.0); i += 1; }
    check_fused(&x, &w, 1.0e-6, "zero");
    // Signed zeros + zero weights.
    i = 0;
    while i < 1024 {
        x[i] = if i % 2 == 0 { 0.0 } else { -0.0 };
        w[i] = 0.0;
        i += 1;
    }
    check_fused(&x, &w, 1.0e-6, "signed-zero/zero-w");
    // Amax ties both signs (first wins) + -127.5 clamp edge:
    // max=2.0 first, later -2.0 tie, value giving iscale*v=-127.5.
    fill(&mut x, 233, 0.5);
    fill(&mut w, 234, 1.0);
    x[0] = 2.0; x[1] = -2.0; x[2] = 2.0078125; // >amax, new max
    x[256] = -2.0; x[257] = 2.0;               // neg first wins
    x[512] = 1.0; x[513] = -1.00390625;         // tie-ish edge
    check_fused(&x, &w, 1.0e-6, "ties");
    // Random scales incl. tiny (subnormal y) and huge.
    fill(&mut x, 235, 1.0);
    check_fused(&x, &w, 1.0e-6, "random");
    fill(&mut x, 236, 1.0e-30);
    check_fused(&x, &w, 0.0, "tiny-eps0");
    fill(&mut x, 237, 1.0e18);
    fill(&mut w, 238, 1.0e-18);
    check_fused(&x, &w, 1.0e-6, "huge-x/tiny-w");
    // Negative weights.
    fill(&mut x, 239, 2.0);
    i = 0;
    while i < 1024 { w[i] = -1.5; i += 1; }
    check_fused(&x, &w, 1.0e-5, "negative-w");
    // n % 256 != 0 fallback.
    let mut x2: Vec<f32> = Vec::new();
    let mut w2: Vec<f32> = Vec::new();
    i = 0;
    while i < 300 { x2.push(0.25); w2.push(2.0); i += 1; }
    check_fused(&x2, &w2, 1.0e-6, "fallback-300");

    // ---- prefill quantize_repack vs per-token quantize_block ----
    check_repack(0, 8, 512, 240, 1.0, "n0-tail-all");
    check_repack(1, 8, 512, 241, 1.0, "n1-zero-token");
    check_repack(5, 8, 1024, 242, 1.0, "n5-of-8");
    check_repack(8, 8, 512, 243, 1.0e-20, "n8-full-tiny");
    check_repack(32, 32, 1024, 244, 100.0, "n32-full");
    check_repack(3, 32, 256, 245, 1.0, "n3-of-32");
    println!("producer memcmp gate: PASS");
}
'''


def main():
    if len(sys.argv) != 3 or sys.argv[1] != "emit":
        print(__doc__)
        return 2
    src = open(SRC).read()
    parts = [extract(src, m) for m in MARKERS]
    # Harness-only derives: Rattle values are linear, so extracted
    # structs need Copy/Drop to be droppable in test scope (same
    # trick as engine-v18-guards/test_guards.py). Arithmetic and
    # layout of the extracted code are untouched.
    body = "\n\n".join(parts)
    body = body.replace("struct Q8K",
                        "#[derive(Clone, Copy)]\nstruct Q8K", 1)
    body = body.replace("struct QuantStats",
                        "#[derive(Clone, Copy)]\nstruct QuantStats", 1)
    body = body.replace("struct ActsT",
                        "#[derive(Drop)]\nstruct ActsT", 1)
    out = "use std::time::Instant;\n\n" + body + "\n" + HARNESS
    with open(sys.argv[2], "w") as f:
        f.write(out)
    print(f"check_producers: emitted {sys.argv[2]} "
          f"({len(parts)} extracted items from engine-v17)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
