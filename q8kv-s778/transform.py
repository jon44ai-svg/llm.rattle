#!/usr/bin/env python3
"""s778: add --kv q8 (q8_0 K+V) to engine-v20-residue/engine.rt.
Q8 attention fns are a mechanical transform of the s234 f16 copies;
write path quantizes in qk_norm_rope_kv; default/f16 untouched."""
import re

P = "engine-v20-residue/engine.rt"
s = open(P).read()


def rep(a, b, n=1):
    global s
    assert s.count(a) >= n, (a[:70], s.count(a))
    s = s.replace(a, b, n)


helpers = '''
/// s778 q8_0 KV (opt-in --kv q8): 32-elem blocks, f16 scale +
/// 32 i8 = 34 B (1.0625 B/val), ggml q8_0 layout. Element index
/// space matches f32/f16 caches; byte offset = (at/32)*34.
fn kv8_store(cache: &mut [u8], base: usize, vals: &[f32]) {
    assert!(vals.len() % 32 == 0 && base % 32 == 0);
    let mut b = 0;
    while b < vals.len() / 32 {
        let mut amax = 0.0f32;
        let mut i = 0;
        while i < 32 {
            let a = vals[b * 32 + i];
            let aa = if a < 0.0 { -a } else { a };
            if aa > amax { amax = aa; }
            i += 1;
        }
        let at = (base / 32 + b) * 34;
        if amax == 0.0 {
            cache[at] = 0;
            cache[at + 1] = 0;
            i = 0;
            while i < 32 { cache[at + 2 + i] = 0; i += 1; }
        } else {
            let bits = f32_to_f16(amax / 127.0);
            let d = f16_to_f32(bits);
            cache[at] = (bits & 0xff) as u8;
            cache[at + 1] = (bits >> 8) as u8;
            let id = 1.0f32 / d;
            i = 0;
            while i < 32 {
                // round-half-up: trunc(x + 256.5) - 256, x in
                // [-127, 127] so the trunc argument stays > 0.
                let q = (vals[b * 32 + i] * id + 256.5) as i32 - 256;
                let qc = if q > 127 { 127 }
                    else if q < -127 { -127 } else { q };
                cache[at + 2 + i] = qc as u8;
                i += 1;
            }
        }
        b += 1;
    }
}
#[inline]
fn kv8_elem(cache: &[u8], at: usize) -> f32 {
    let blk = (at / 32) * 34;
    let d = f16_to_f32((cache[blk] as u16)
        | ((cache[blk + 1] as u16) << 8));
    d * ((cache[blk + 2 + (at % 32)] as i8) as f32)
}
/// Dequantize 16 q8_0 KV elements at element index at (at%32 in
/// {0,16}) to f32: widen i8 bytes, scale by the block f16 d.
#[inline]
fn kv8_load(cache: &[u8], at: usize) -> Simd<f32, 16> {
    let blk = (at / 32) * 34;
    let d = f16_to_f32((cache[blk] as u16)
        | ((cache[blk + 1] as u16) << 8));
    let off = blk + 2 + (at % 32);
    let b = Simd::<u8, 16>::from_slice(&cache[off..off + 16])
        .cast::<i16>();
    let signed = b - ((b >> Simd::splat(7i16))
        * Simd::splat(256i16));
    signed.cast::<i32>().cast::<f32>() * Simd::splat(d)
}

'''
rep("// ---------- GGUF header parse ----------",
    helpers + "// ---------- GGUF header parse ----------")

start = s.index("// ---- s234: f16 copies")
end = s.index("/// Masked SIMD argmax")
q = s[start:end]
q = q.replace("s234: f16 copies", "s778: q8_0 copies")
q = q.replace("_f16", "_q8").replace("&[u16]", "&[u8]")
q = q.replace("kv16_load", "kv8_load")
q = re.sub(r"f16_to_f32\((\w+cache)\[([^\]]+)\]\)",
           r"kv8_elem(\1, \2)", q)
q = q.replace("Dispatched\n// from main when --kv f16.",
              "Dispatched\n// from main when --kv q8. Lossy.")
assert "f16_to_f32" not in q and "_f16" not in q
s = s[:end] + q + s[end:]

rep("""                   kcache16: &mut [u16],
                   vcache16: &mut [u16], kv_f16: bool,""",
    """                   kcache16: &mut [u16],
                   vcache16: &mut [u16], kv_f16: bool,
                   kcache8: &mut [u8], vcache8: &mut [u8],
                   kv_q8: bool,""")
rep("""            let base = ((li * nkv + j) * cap + pos) * d;
            let mut i = 0;
            while i < d {
                if kv_f16 {""",
    """            let base = ((li * nkv + j) * cap + pos) * d;
            if kv_q8 {
                assert!(d % 32 == 0);
                kv8_store(kcache8, base, &k[j * d..(j + 1) * d]);
                kv8_store(vcache8, base, &v[j * d..(j + 1) * d]);
                j += 1;
                continue;
            }
            let mut i = 0;
            while i < d {
                if kv_f16 {""")
rep("""        let inv = Simd::<f32, 16>::splat(
            1.0 / (ss / (d as f32) + eps).sqrt());
        let mut c = 0;
        while c < half {
            let a = Simd::<f32, 16>::from_slice(&k[base + c..base + c + 16]);""",
    """        let inv = Simd::<f32, 16>::splat(
            1.0 / (ss / (d as f32) + eps).sqrt());
        let mut kq = [0.0f32; 128];
        let mut vq = [0.0f32; 128];
        let mut c = 0;
        while c < half {
            let a = Simd::<f32, 16>::from_slice(&k[base + c..base + c + 16]);""")
rep("""            if kv_f16 {
                // s234/s192: same f32 values, RNE to f16.""",
    """            if kv_q8 {
                (an * cv - bn * sv)
                    .copy_to_slice(&mut kq[c..c + 16]);
                (bn * cv + an * sv)
                    .copy_to_slice(&mut kq[half + c..half + c + 16]);
                Simd::<f32, 16>::from_slice(
                    &v[base + c..base + c + 16])
                    .copy_to_slice(&mut vq[c..c + 16]);
                Simd::<f32, 16>::from_slice(
                    &v[base + half + c..base + half + c + 16])
                    .copy_to_slice(&mut vq[half + c..half + c + 16]);
            } else if kv_f16 {
                // s234/s192: same f32 values, RNE to f16.""")
rep("""            c += 16;
        }
        j += 1;
    }
}

// ---------- engine-v5 decode""",
    """            c += 16;
        }
        if kv_q8 {
            kv8_store(kcache8, kvbase, &kq);
            kv8_store(vcache8, kvbase, &vq);
        }
        j += 1;
    }
}

// ---------- engine-v5 decode""")

rep("let mut kv_auto = false; // s314: --kv auto, T=4096",
    "let mut kv_auto = false; // s314: --kv auto, T=4096\n"
    "    let mut kv_q8 = false; // s778: --kv q8 (q8_0 K+V)")
rep("""                if val == "f32" {
                    kv_f16 = false;
                    kv_auto = false;
                } else if val == "f16" {
                    kv_f16 = true;
                    kv_auto = false;
                } else if val == "auto" {
                    kv_auto = true;
                } else {
                    fail(format!("bad --kv \\"{}\\" (f32|f16|auto)",""",
    """                if val == "f32" {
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
                    fail(format!("bad --kv \\"{}\\" (f32|f16|q8|auto)",""")
s = s.replace("[--kv f32|f16|auto]", "[--kv f32|f16|q8|auto]")

rep('if kv_f16 { "f16" } else { "f32" },',
    'if kv_q8 { "q8" } else if kv_f16 { "f16" } else { "f32" },')
rep("""             cfg.layers * nkv * d
                 * if kv_f16 { 4 } else { 8 });""",
    """             if kv_q8 {
                 cfg.layers * nkv * d / 32 * 34 * 2
             } else {
                 cfg.layers * nkv * d
                     * if kv_f16 { 4 } else { 8 }
             });""")
rep("""    let mut kcache32 =
        vec![0.0f32; if kv_f16 { 0 } else { kv_elems }];
    let mut vcache32 =
        vec![0.0f32; if kv_f16 { 0 } else { kv_elems }];
    let mut kcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];
    let mut vcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];""",
    """    if kv_q8 && d % 32 != 0 {
        fail(format!("--kv q8 needs head_dim % 32 == 0, got {}", d));
    }
    let mut kcache32 = vec![0.0f32;
        if kv_f16 || kv_q8 { 0 } else { kv_elems }];
    let mut vcache32 = vec![0.0f32;
        if kv_f16 || kv_q8 { 0 } else { kv_elems }];
    let mut kcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];
    let mut vcache16 =
        vec![0u16; if kv_f16 { kv_elems } else { 0 }];
    let kv8_bytes = kv_elems / 32 * 34;
    let mut kcache8 =
        vec![0u8; if kv_q8 { kv8_bytes } else { 0 }];
    let mut vcache8 =
        vec![0u8; if kv_q8 { kv8_bytes } else { 0 }];""")

assert s.count("kv_f16, li, cap);") == 2
s = s.replace("kv_f16, li, cap);",
              "kv_f16,\n                        &mut kcache8, &mut vcache8,\n"
              "                        kv_q8, li, cap);", 1)
s = s.replace("kv_f16, li, cap);",
              "kv_f16,\n                            &mut kcache8, &mut vcache8,\n"
              "                            kv_q8, li, cap);", 1)

rep("""                if attn_mode != 2 && d == 128 {
                    if kv_f16 {
                        attn_prefill_simd_f16(""",
    """                if attn_mode != 2 && d == 128 {
                    if kv_q8 {
                        attn_prefill_simd_q8(&q_c, &kcache8, &vcache8,
                                      &mut attn_c, li, nq, nkv,
                                      group, cap, chunk_start, n,
                                      attn_scale, &mut scores,
                                      &mut probs, &mut scores_b,
                                      &mut probs_b, attn_mode == 1, attn_mode == 3);
                    } else if kv_f16 {
                        attn_prefill_simd_f16(""")
rep("""            if attn_mode != 2 && d == 128 {
                if kv_f16 {
                    attn_decode_simd_f16(""",
    """            if attn_mode != 2 && d == 128 {
                if kv_q8 {
                    attn_decode_simd_q8(&q, &kcache8, &vcache8,
                                 &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs,
                                 &mut scores_b, &mut probs_b,
                                 attn_mode == 1, attn_mode == 3);
                } else if kv_f16 {
                    attn_decode_simd_f16(""")

# scalar fallbacks: K/V x prefill/decode, insert q8 arm first
for cache in ("kcache", "vcache"):
    pat = re.compile(
        r"( *)if kv_f16 \{\n( *)f16_to_f32\(" + cache +
        r"16\[kbase \+ s \* d \+ i\]\)")
    s, n = pat.subn(
        r"\1if kv_q8 {\n\2kv8_elem(&" + cache +
        r"8, kbase + s * d + i)\n\1} else if kv_f16 {\n"
        r"\2f16_to_f32(" + cache + r"16[kbase + s * d + i])", s)
    assert n == 2, (cache, n)

open(P, "w").write(s)
print("transform ok")
