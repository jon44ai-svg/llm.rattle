#!/usr/bin/env python3
"""s877: anchor-asserted transform of shipped engine-v20-residue
engine.rt -> this dir's engine.rt. Copy-only; default unchanged.
Adds --kv intqk (repacked-K int-QK + vexp + q8 V decode via
intqk_attn.c foreign TU, UNPROVED), dual-K storage (q8 layout
kept for prefill/fallback), score-mode klpos dump pos1984..2047.
Re-run after any shipped-engine change; anchors fail loud."""
import pathlib

HERE = pathlib.Path(__file__).parent
s = (HERE.parent / "engine-v20-residue" / "engine.rt").read_text()


def sub(old, new, count=1):
    global s
    assert s.count(old) == count, (s.count(old), old[:80])
    s = s.replace(old, new)


sub("#![dialect(Rust)]\n",
    "#![dialect(Rust)]\n\n// s877 COPY of shipped engine-v20-residue + opt-in\n"
    "// --kv intqk: repacked-K int-QK + vector exp + q8 V decode\n"
    "// attention (intqk_attn.c foreign TU, UNPROVED, s875).\n"
    "// Default unchanged; prefill/q8 fallback via dual-K store.\n"
    "// See intqkeng-s877/README.md. Transform: transform.py.\n")

# foreign TU boundary
sub("""    fn tiled_mmap_file(path: *const u8,
                       len_out: *mut usize) -> *mut u8;
}""",
    """    fn tiled_mmap_file(path: *const u8,
                       len_out: *mut usize) -> *mut u8;
    // s877 int-QK+vexp TU (intqk_attn.c). UNPROVED.
    fn intqk_supported() -> i32;
    fn intqk_store_k(row: *const f32, repack: *mut u8,
                     scales: *mut f32, elem_base: usize);
    fn intqk_attn_decode(q: *const f32, krepack: *const u8,
                         kscales: *const f32,
                         vcache8: *const u8, attn: *mut f32,
                         li: i32, nkv: i32, group: i32,
                         cap: i32, pos: i32, scale: f32,
                         scores: *mut f32, probs: *mut f32,
                         scores_b: *mut f32,
                         probs_b: *mut f32) -> i32;
}""")

# KV append signature + repacked-K store hook
sub("""                   kcache8: &mut [u8], vcache8: &mut [u8],
                   kv_q8: bool,
                   li: usize, cap: usize) {""",
    """                   kcache8: &mut [u8], vcache8: &mut [u8],
                   kv_q8: bool,
                   krepack: &mut [u8], kscales: &mut [f32],
                   kv_intqk: bool,
                   li: usize, cap: usize) {""")
sub("""        if kv_q8 {
            kv8_store(kcache8, kvbase, &kq);
            kv8_store(vcache8, kvbase, &vq);
        }""",
    """        if kv_q8 {
            kv8_store(kcache8, kvbase, &kq);
            kv8_store(vcache8, kvbase, &vq);
            if kv_intqk {
                // s877 dual-K: repacked row for int-QK decode
                // (vectorized quantize in TU; no-op unsupported).
                unsafe {
                    intqk_store_k(kq.as_ptr(),
                                  krepack.as_mut_ptr(),
                                  kscales.as_mut_ptr(), kvbase)
                };
            }
        }""")

# flag parse
sub("[--attn simd|w|exact|gqa|online] [--kv f32|f16|q8|auto] [--vnni auto|off|prefill|decode|all] [--tiled] [--debug] [--score] [prompt_csv] [gen]",
    "[--attn simd|w|exact|gqa|online] [--kv f32|f16|q8|intqk|auto] [--vnni auto|off|prefill|decode|all] [--tiled] [--debug] [--score] [prompt_csv] [gen]")
sub('    let mut kv_q8 = false; // s778: --kv q8 (q8_0 K+V)',
    '    let mut kv_q8 = false; // s778: --kv q8 (q8_0 K+V)\n'
    '    let mut kv_intqk = false; // s877: --kv intqk (implies q8 V + dual K)')
sub("""                if val == "f32" {
                    kv_f16 = false;
                    kv_auto = false;
                    kv_q8 = false;
                } else if val == "f16" {
                    kv_f16 = true;
                    kv_auto = false;
                    kv_q8 = false;
                } else if val == "q8" || val == "q8_0" {
                    kv_f16 = false;
                    kv_auto = false;
                    kv_q8 = true;
                } else if val == "auto" {
                    kv_auto = true;
                    kv_q8 = false;
                } else {
                    fail(format!("bad --kv \\"{}\\" (f32|f16|q8|auto)",
                                 val));
                }""",
    """                if val == "f32" {
                    kv_f16 = false;
                    kv_auto = false;
                    kv_q8 = false;
                    kv_intqk = false;
                } else if val == "f16" {
                    kv_f16 = true;
                    kv_auto = false;
                    kv_q8 = false;
                    kv_intqk = false;
                } else if val == "q8" || val == "q8_0" {
                    kv_f16 = false;
                    kv_auto = false;
                    kv_q8 = true;
                    kv_intqk = false;
                } else if val == "intqk" {
                    kv_f16 = false;
                    kv_auto = false;
                    kv_q8 = true;
                    kv_intqk = true;
                } else if val == "auto" {
                    kv_auto = true;
                    kv_q8 = false;
                    kv_intqk = false;
                } else {
                    fail(format!("bad --kv \\"{}\\" (f32|f16|q8|intqk|auto)",
                                 val));
                }""")

# banner + allocation
sub('             if kv_q8 { "q8" } else if kv_f16 { "f16" } else { "f32" },',
    '             if kv_intqk { "intqk" } else if kv_q8 { "q8" } else if kv_f16 { "f16" } else { "f32" },')
sub("""             if kv_q8 {
                 cfg.layers * nkv * d / 32 * 34 * 2
             } else {""",
    """             if kv_intqk {
                 // q8 K+V + repacked K (128B) + scales (16B)
                 cfg.layers * nkv * (d / 32 * 34 * 2 + d + 16)
             } else if kv_q8 {
                 cfg.layers * nkv * d / 32 * 34 * 2
             } else {""")
sub("""    if kv_q8 && d % 32 != 0 {
        fail(format!("--kv q8 needs head_dim % 32 == 0, got {}", d));
    }""",
    """    if kv_q8 && d % 32 != 0 {
        fail(format!("--kv q8 needs head_dim % 32 == 0, got {}", d));
    }
    if kv_intqk && d != 128 {
        fail(format!("--kv intqk needs head_dim == 128, got {}", d));
    }
    if kv_intqk {
        println!("intqk supported={} (0 = q8 decode fallback)",
                 unsafe { intqk_supported() });
    }""")
sub("""    let mut vcache8 =
        vec![0u8; if kv_q8 { kv8_bytes } else { 0 }];""",
    """    let mut vcache8 =
        vec![0u8; if kv_q8 { kv8_bytes } else { 0 }];
    // s877 dual-K repacked store (intqk only).
    let mut krepack =
        vec![0u8; if kv_intqk { kv_elems } else { 0 }];
    let mut kscales =
        vec![0.0f32; if kv_intqk { kv_elems / 32 } else { 0 }];""")

# append call sites (prefill + decode)
sub("kv_q8, li, cap);",
    "kv_q8, &mut krepack, &mut kscales, kv_intqk, li, cap);",
    count=2)

# decode dispatch: intqk TU first (simd mode), q8 fallback
sub("""            } else if attn_mode != 2 && d == 128 {
                if kv_q8 {
                    attn_decode_simd_q8(&q, &kcache8, &vcache8,""",
    """            } else if attn_mode != 2 && d == 128 {
                if kv_intqk && attn_mode == 0 && unsafe {
                    intqk_attn_decode(
                        q.as_ptr(), krepack.as_ptr(),
                        kscales.as_ptr(), vcache8.as_ptr(),
                        attn.as_mut_ptr(), li as i32,
                        nkv as i32, group as i32, cap as i32,
                        pos as i32, attn_scale,
                        scores.as_mut_ptr(), probs.as_mut_ptr(),
                        scores_b.as_mut_ptr(),
                        probs_b.as_mut_ptr()) == 1
                } {
                    // s877 handled in TU
                } else if kv_q8 {
                    attn_decode_simd_q8(&q, &kcache8, &vcache8,""")

# score-mode full-logits dump for KL gate (s866 shape)
anchor = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""
fmt16 = " ".join(["{:.6}"] * 16)
args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
sub(anchor, anchor + f"""                if pos >= 1984 && pos <= 2047 {{
                    println!("klpos pos={{}} vocab={{}}", pos, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}",
                                 pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base,
                                 logits[base]);
                        base += 1;
                    }}
                }}
""")

(HERE / "engine.rt").write_text(s)
print("wrote engine.rt", len(s))
