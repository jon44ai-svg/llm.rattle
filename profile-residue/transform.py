#!/usr/bin/env python3
"""s671: derive instrumented copies from shipped engine-v20-vnni.
Timers only; no arithmetic/order/layout change. Anchor-asserted.
Outputs (this dir): engine_profile.rt, vnni_prefill_prof.c,
vnni_decode_prof.c. TU copies add clock_gettime accumulators +
vnni_prof_{prefill,decode}(kind) getters; engine snapshots TU
counters after prefill (excludes load-time dispatch bench)."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v20-vnni")

P = ["embed_zero", "norm", "quant", "mm", "transpose", "qk",
     "attn", "resid", "silu", "final"]
D = ["embed", "norm_quant", "mv", "qk", "attn", "quant_wo_down",
     "resid_silu", "mv_head", "sample"]

def rep(s, old, new, tag):
    assert s.count(old) == 1, f"{tag}: count={s.count(old)}"
    return s.replace(old, new)

def T(i): return f"{i}let tp = Instant::now();\n"
def E(b, i): return f"{i}prof.{b} += tp.elapsed().as_nanos();\n"

s = open(os.path.join(SRC, "engine.rt")).read()

# extern getters + Prof struct + init + snapshot vars
s = rep(s, """    fn vnni_prefill_matmat(m: *mut u8, qs: *const i8,
                           ad: *const f32, t: i32,
                           out: *mut f32) -> i32;
}""", """    fn vnni_prefill_matmat(m: *mut u8, qs: *const i8,
                           ad: *const f32, t: i32,
                           out: *mut f32) -> i32;
    fn vnni_prof_prefill(kind: i32) -> i64;
    fn vnni_prof_decode(kind: i32) -> i64;
}""", "extern")
fields = "".join(f"    p_{n}: u128,\n" for n in P) + \
         "".join(f"    d_{n}: u128,\n" for n in D)
init = ", ".join([f"p_{n}: 0" for n in P] + [f"d_{n}: 0" for n in D])
s = rep(s, "fn main() {",
        f"struct Prof {{\n{fields}}}\n"
        f"fn prof_zero() -> Prof {{ Prof {{ {init} }} }}\n\nfn main() {{",
        "struct")
s = rep(s, "    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };",
        "    let mut qstats = QuantStats { ns: 0, calls: 0, blocks: 0 };\n"
        "    let mut prof = prof_zero();\n"
        "    let mut prof_tu_pre_bsum: i64 = 0;\n"
        "    let mut prof_tu_pre_body: i64 = 0;\n"
        "    let mut prof_tu_pre_calls: i64 = 0;\n"
        "    let mut prof_tu_dec_prep0: i64 = 0;\n"
        "    let mut prof_tu_dec_body0: i64 = 0;\n"
        "    let mut prof_tu_dec_calls0: i64 = 0;", "init")

I12, I16 = " " * 12, " " * 16
# --- prefill embed/zero ---
s = rep(s, f"{I12}let mut t = 0;\n{I12}while t < t_count * h",
        T(I12) + f"{I12}let mut t = 0;\n{I12}while t < t_count * h", "p_embed0")
s = rep(s, f"{I12}li = 0;\n{I12}while li < cfg.layers {{",
        E("p_embed_zero", I12) + f"{I12}li = 0;\n{I12}while li < cfg.layers {{",
        "p_embed1")
# --- prefill qkv block ---
old = f"""{I16}t = 0;
{I16}while t < n {{
{I16}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.attn_norm,
{I16}                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
{I16}    t += 1;
{I16}}}
{I16}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);
{I16}matmat_any(arena_opt, &store, &fb, lw.wq, &at, t_count, &mut out_c);
{I16}transpose_rt(&out_c, &mut q_c, nq * d, t_count, n);
{I16}matmat_any(arena_opt, &store, &fb, lw.wk, &at, t_count, &mut out_c);
{I16}transpose_rt(&out_c, &mut k_c, nkv * d, t_count, n);
{I16}matmat_any(arena_opt, &store, &fb, lw.wv, &at, t_count, &mut out_c);
{I16}transpose_rt(&out_c, &mut v_c, nkv * d, t_count, n);"""
new = T(I16) + old.split(f"{I16}quantize_repack")[0] + E("p_norm", I16) \
    + T(I16) + f"{I16}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);\n" \
    + E("p_quant", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wq, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) + T(I16) \
    + f"{I16}transpose_rt(&out_c, &mut q_c, nq * d, t_count, n);\n" \
    + E("p_transpose", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wk, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) + T(I16) \
    + f"{I16}transpose_rt(&out_c, &mut k_c, nkv * d, t_count, n);\n" \
    + E("p_transpose", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wv, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) + T(I16) \
    + f"{I16}transpose_rt(&out_c, &mut v_c, nkv * d, t_count, n);\n" \
    + E("p_transpose", I16).rstrip("\n")
s = rep(s, old, new, "p_qkv")
# --- prefill qk + attn ---
s = rep(s, f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    let pos_t = chunk_start + t;\n{I16}    qk_norm_rope_kv(",
        T(I16) + f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    let pos_t = chunk_start + t;\n{I16}    qk_norm_rope_kv(",
        "p_qk0")
s = rep(s, f"{I16}// v6: attention phase over the filled chunk KV.",
        E("p_qk", I16) + T(I16) + f"{I16}// v6: attention phase over the filled chunk KV.",
        "p_attn0")
old = f"""{I16}quantize_repack(&attn_c, n, t_count, nq * d, &mut at, &mut qstats);
{I16}matmat_any(arena_opt, &store, &fb, lw.wo, &at, t_count, &mut out_c);
{I16}let mut i = 0; // reused by SiLU/down/last-chunk below
{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);"""
new = E("p_attn", I16) + T(I16) \
    + f"{I16}quantize_repack(&attn_c, n, t_count, nq * d, &mut at, &mut qstats);\n" \
    + E("p_quant", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wo, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) \
    + f"{I16}let mut i = 0; // reused by SiLU/down/last-chunk below\n" \
    + T(I16) + f"{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);\n" \
    + E("p_resid", I16).rstrip("\n")
s = rep(s, old, new, "p_wo")
# --- prefill ffn norm/quant/gate/up/transpose ---
old = f"""{I16}t = 0;
{I16}while t < n {{
{I16}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,
{I16}                 &mut hn_c[t * h..(t + 1) * h], h, cfg.eps);
{I16}    t += 1;
{I16}}}
{I16}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);
{I16}matmat_any(arena_opt, &store, &fb, lw.wgate, &at, t_count, &mut out_c);
{I16}transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);
{I16}matmat_any(arena_opt, &store, &fb, lw.wup, &at, t_count, &mut out_c);
{I16}transpose_rt(&out_c, &mut act_c, ffn, t_count, n);"""
new = T(I16) + old.split(f"{I16}quantize_repack")[0] + E("p_norm", I16) \
    + T(I16) + f"{I16}quantize_repack(&hn_c, n, t_count, h, &mut at, &mut qstats);\n" \
    + E("p_quant", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wgate, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) + T(I16) \
    + f"{I16}transpose_rt(&out_c, &mut gate_c, ffn, t_count, n);\n" \
    + E("p_transpose", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wup, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) + T(I16) \
    + f"{I16}transpose_rt(&out_c, &mut act_c, ffn, t_count, n);\n" \
    + E("p_transpose", I16).rstrip("\n")
s = rep(s, old, new, "p_ffn")
# --- prefill silu + down ---
s = rep(s, f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    i = 0;\n{I16}    while i < ffn {{",
        T(I16) + f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    i = 0;\n{I16}    while i < ffn {{",
        "p_silu0")
old = f"""{I16}quantize_repack(&act_c, n, t_count, ffn, &mut at, &mut qstats);
{I16}matmat_any(arena_opt, &store, &fb, lw.wdown, &at, t_count, &mut out_c);
{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);
{I16}li += 1;"""
new = E("p_silu", I16) + T(I16) \
    + f"{I16}quantize_repack(&act_c, n, t_count, ffn, &mut at, &mut qstats);\n" \
    + E("p_quant", I16) + T(I16) \
    + f"{I16}matmat_any(arena_opt, &store, &fb, lw.wdown, &at, t_count, &mut out_c);\n" \
    + E("p_mm", I16) + T(I16) \
    + f"{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);\n" \
    + E("p_resid", I16) + f"{I16}li += 1;"
s = rep(s, old, new, "p_down")
# --- prefill final ---
s = rep(s, f"{I12}let last_chunk = chunk_start + n >= prompt.len();",
        T(I12) + f"{I12}let last_chunk = chunk_start + n >= prompt.len();", "p_final0")
s = rep(s, f"{I12}let chunk_ns = t_chunk.elapsed().as_nanos();",
        E("p_final", I12) + f"{I12}let chunk_ns = t_chunk.elapsed().as_nanos();", "p_final1")
# --- snapshot after prefill ---
s = rep(s, '    print_rss("after_prefill");',
        '    print_rss("after_prefill");\n'
        '    prof_tu_pre_bsum = unsafe { vnni_prof_prefill(0) };\n'
        '    prof_tu_pre_body = unsafe { vnni_prof_prefill(1) };\n'
        '    prof_tu_pre_calls = unsafe { vnni_prof_prefill(2) };\n'
        '    prof_tu_dec_prep0 = unsafe { vnni_prof_decode(0) };\n'
        '    prof_tu_dec_body0 = unsafe { vnni_prof_decode(1) };\n'
        '    prof_tu_dec_calls0 = unsafe { vnni_prof_decode(2) };', "snap")

I8 = " " * 8
# --- decode embed ---
s = rep(s, f"{I8}embed_any(&store, &fb, emb, tok_id, &mut x);",
        T(I8) + f"{I8}embed_any(&store, &fb, emb, tok_id, &mut x);\n"
        + E("d_embed", I8).rstrip("\n"), "d_embed")
# --- decode qkv ---
old = f"""{I12}rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h, cfg.eps,
{I12}                    &mut acts, &mut qstats);
{I12}matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q);
{I12}matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k);
{I12}matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v);"""
new = T(I12) + f"""{I12}rmsnorm_quant_fused(&x, &lw.attn_norm, &mut hn, h, cfg.eps,
{I12}                    &mut acts, &mut qstats);
""" + E("d_norm_quant", I12) + T(I12) \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wq, &hn, &acts, &mut q);\n" \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wk, &hn, &acts, &mut k);\n" \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wv, &hn, &acts, &mut v);\n" \
    + E("d_mv", I12).rstrip("\n")
s = rep(s, old, new, "d_qkv")
# --- decode qk + attn ---
s = rep(s, f"{I12}qk_norm_rope_kv(&mut q, &mut k, &v,",
        T(I12) + f"{I12}qk_norm_rope_kv(&mut q, &mut k, &v,", "d_qk0")
s = rep(s, f"{I12}let mut j = 0; // scalar-attn fallback below reuses j",
        E("d_qk", I12) + T(I12) + f"{I12}let mut j = 0; // scalar-attn fallback below reuses j",
        "d_attn0")
# --- decode wo (split quant) + resid ---
old = f"""{I12}matvec_rep(&store, &fb, lw.wo, &attn, &mut proj, &mut acts, &mut qstats);
{I12}let mut i = 0;
{I12}while i < h {{
{I12}    x[i] += proj[i];
{I12}    i += 1;
{I12}}}"""
new = E("d_attn", I12) + T(I12) \
    + f"{I12}quantize_input(&attn, lw.wo.cols, &mut acts, &mut qstats);\n" \
    + E("d_quant_wo_down", I12) + T(I12) \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wo, &attn, &acts, &mut proj);\n" \
    + E("d_mv", I12) + T(I12) + f"""{I12}let mut i = 0;
{I12}while i < h {{
{I12}    x[i] += proj[i];
{I12}    i += 1;
{I12}}}
""" + E("d_resid_silu", I12).rstrip("\n")
s = rep(s, old, new, "d_wo")
# --- decode ffn ---
old = f"""{I12}rmsnorm_quant_fused(&x, &lw.ffn_norm, &mut hn, h, cfg.eps,
{I12}                    &mut acts, &mut qstats);
{I12}matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);
{I12}matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);
{I12}i = 0;
{I12}while i < ffn {{
{I12}    act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
{I12}    i += 1;
{I12}}}
{I12}matvec_rep(&store, &fb, lw.wdown, &act, &mut proj, &mut acts, &mut qstats);
{I12}i = 0;
{I12}while i < h {{
{I12}    x[i] += proj[i];
{I12}    i += 1;
{I12}}}
{I12}li += 1;"""
new = T(I12) + f"""{I12}rmsnorm_quant_fused(&x, &lw.ffn_norm, &mut hn, h, cfg.eps,
{I12}                    &mut acts, &mut qstats);
""" + E("d_norm_quant", I12) + T(I12) \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wgate, &hn, &acts, &mut gate);\n" \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wup, &hn, &acts, &mut up);\n" \
    + E("d_mv", I12) + T(I12) + f"""{I12}i = 0;
{I12}while i < ffn {{
{I12}    act[i] = (gate[i] / (1.0 + (-gate[i]).exp())) * up[i];
{I12}    i += 1;
{I12}}}
""" + E("d_resid_silu", I12) + T(I12) \
    + f"{I12}quantize_input(&act, lw.wdown.cols, &mut acts, &mut qstats);\n" \
    + E("d_quant_wo_down", I12) + T(I12) \
    + f"{I12}matvec_q_rep(&store, &fb, lw.wdown, &act, &acts, &mut proj);\n" \
    + E("d_mv", I12) + T(I12) + f"""{I12}i = 0;
{I12}while i < h {{
{I12}    x[i] += proj[i];
{I12}    i += 1;
{I12}}}
""" + E("d_resid_silu", I12) + f"{I12}li += 1;"
s = rep(s, old, new, "d_ffn")
# --- decode head + sample ---
old = f"""{I12}rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
{I12}                    &mut acts, &mut qstats);"""
new = T(I12) + old + "\n" + E("d_norm_quant", I12) + T(I12).rstrip("\n")
s = rep(s, old, new, "d_head0")
s = rep(s, f"""{I12}if temp <= 0.0 && !debug {{
{I12}    if !fused {{
{I12}        best = argmax_masked_simd(&logits, &mask_bias, vocab);""",
        E("d_mv_head", I12) + T(I12) + f"""{I12}if temp <= 0.0 && !debug {{
{I12}    if !fused {{
{I12}        best = argmax_masked_simd(&logits, &mask_bias, vocab);""",
        "d_sample0")
s = rep(s, f"{I12}}}\n{I8}}}\n{I8}let step_ns = t_step.elapsed().as_nanos();",
        f"{I12}}}\n" + E("d_sample", I12) + f"{I8}}}\n{I8}let step_ns = t_step.elapsed().as_nanos();",
        "d_sample1")
# --- print prof before done ---
prints = "".join(f'    println!("prof p {n} ns={{}}", prof.p_{n});\n' for n in P)
prints += "".join(f'    println!("prof d {n} ns={{}}", prof.d_{n});\n' for n in D)
prints += ('    println!("prof tu_prefill bsum_ns={} body_ns={} calls={}",\n'
           '             prof_tu_pre_bsum, prof_tu_pre_body, prof_tu_pre_calls);\n'
           '    println!("prof tu_decode prep_ns={} body_ns={} calls={}",\n'
           '             unsafe { vnni_prof_decode(0) } - prof_tu_dec_prep0,\n'
           '             unsafe { vnni_prof_decode(1) } - prof_tu_dec_body0,\n'
           '             unsafe { vnni_prof_decode(2) } - prof_tu_dec_calls0);\n'
           '    println!("prof meta prefill_ns={} decode_ns={} decode_steps={}",\n'
           '             prefill_ns, decode_ns, decode_steps);\n')
s = rep(s, '    println!("done gen={}", generated.len());',
        prints + '    println!("done gen={}", generated.len());', "print")
open(os.path.join(HERE, "engine_profile.rt"), "w").write(s)
print("engine_profile.rt ok")

# --- TU copies ---
PRE = ('#include <time.h>\nstatic long long prof_a, prof_b, prof_calls;\n'
       'static long long prof_now(void){struct timespec ts;'
       'clock_gettime(CLOCK_MONOTONIC,&ts);'
       'return (long long)ts.tv_sec*1000000000LL+ts.tv_nsec;}\n')
c = open(os.path.join(SRC, "vnni_prefill.c")).read()
c = rep(c, '#include <string.h>', '#include <string.h>\n' + PRE +
        'long long vnni_prof_prefill(int k){return k==0?prof_a:k==1?prof_b:prof_calls;}\n',
        "tu_pre_head")
# lane macro: time bsum loop, then body to macro end
c = rep(c, "    const int J = m->type == 4 ? 8 : 16;                               \\\n"
           "    const int C = m->type == 4 ? 8 : 4;                                \\\n"
           "    int bsum[B][64][16];",
        "    const int J = m->type == 4 ? 8 : 16;                               \\\n"
        "    const int C = m->type == 4 ? 8 : 4;                                \\\n"
        "    long long _pt0 = prof_now();                                       \\\n"
        "    int bsum[B][64][16];", "tu_pre_t0")
c = rep(c, "          bsum[b][blk][j] = s;                                         \\\n"
           "        }                                                              \\\n"
           "    for (int g = 0; g < m->rows / 16; g++) {",
        "          bsum[b][blk][j] = s;                                         \\\n"
        "        }                                                              \\\n"
        "    long long _pt1 = prof_now(); prof_a += _pt1 - _pt0;                \\\n"
        "    for (int g = 0; g < m->rows / 16; g++) {", "tu_pre_t1")
c = rep(c, "          out[(size_t)(g * 16 + lane) * T + tb + b] = tmp[lane];       \\\n"
           "      }                                                                \\\n"
           "    }                                                                  \\\n"
           "  }",
        "          out[(size_t)(g * 16 + lane) * T + tb + b] = tmp[lane];       \\\n"
        "      }                                                                \\\n"
        "    }                                                                  \\\n"
        "    prof_b += prof_now() - _pt1; prof_calls++;                         \\\n"
        "  }", "tu_pre_t2")
open(os.path.join(HERE, "vnni_prefill_prof.c"), "w").write(c)
print("vnni_prefill_prof.c ok")

c = open(os.path.join(SRC, "vnni_decode.c")).read()
c = rep(c, '#include <string.h>', '#include <string.h>\n' + PRE +
        'long long vnni_prof_decode(int k){return k==0?prof_a:k==1?prof_b:prof_calls;}\n',
        "tu_dec_head")
c = rep(c, "  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;\n"
           "  int bsum4[64][8], bsum6[64][16];",
        "  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;\n"
        "  long long _pt0 = prof_now();\n"
        "  int bsum4[64][8], bsum6[64][16];", "tu_dec_t0")
c = rep(c, "  for (int g16 = 0; g16 < m->rows / 16; g16++) {",
        "  long long _pt1 = prof_now(); prof_a += _pt1 - _pt0;\n"
        "  for (int g16 = 0; g16 < m->rows / 16; g16++) {", "tu_dec_t1")
c = rep(c, "    _mm512_storeu_ps(out + g16 * 16, outv);\n  }\n}",
        "    _mm512_storeu_ps(out + g16 * 16, outv);\n  }\n"
        "  prof_b += prof_now() - _pt1; prof_calls++;\n}", "tu_dec_t2")
open(os.path.join(HERE, "vnni_decode_prof.c"), "w").write(c)
print("vnni_decode_prof.c ok")
