#!/usr/bin/env python3
"""s699: derive instrumented copies from shipped engine-v20-residue.
Timers only; no arithmetic/order/layout change. Anchor-asserted.
Outputs: engine_profile.rt, vnni_prefill_prof.c, vnni_decode_prof.c.
TU prefill: prof_a=bsum-recompute inside lane macro, prof_b=whole
vnni_prefill_matmat_bs entry, prof_calls=entries. TU decode:
prof_a=head-argmax entry time, prof_b=layer matvec entry time."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "engine-v20-residue")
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
s = rep(s, """    fn vnni_prefill_matmat_bs(m: *mut u8, qs: *const i8,
                              ad: *const f32,
                              bsums: *const i16, t: i32,
                              out: *mut f32) -> i32;
}""", """    fn vnni_prefill_matmat_bs(m: *mut u8, qs: *const i8,
                              ad: *const f32,
                              bsums: *const i16, t: i32,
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
        "    let mut prof_tu_dec_head0: i64 = 0;\n"
        "    let mut prof_tu_dec_body0: i64 = 0;\n"
        "    let mut prof_tu_dec_calls0: i64 = 0;", "init")

I12, I16 = " " * 12, " " * 16
# --- prefill embed/zero ---
s = rep(s, f"{I12}let mut t = 0;\n{I12}while t < t_count * h",
        T(I12) + f"{I12}let mut t = 0;\n{I12}while t < t_count * h", "p_embed0")
s = rep(s, f"{I12}li = 0;\n{I12}while li < cfg.layers {{",
        E("p_embed_zero", I12) + f"{I12}li = 0;\n{I12}while li < cfg.layers {{",
        "p_embed1")
# helper: time a single unique line into bucket b at indent i
def line(s, text, b, i, tag):
    return rep(s, text, T(i) + text + "\n" + E(b, i).rstrip("\n"), tag)
def seg_start(s, text, b_prev, i, tag):
    # end previous bucket, start new timer before text
    return rep(s, text, E(b_prev, i) + T(i) + text, tag)

# prefill qkv norm -> quant -> mm/transpose x3
s = rep(s, f"{I16}let lw = &layers[li];\n{I16}t = 0;",
        f"{I16}let lw = &layers[li];\n" + T(I16) + f"{I16}t = 0;", "p_norm0")
s = seg_start(s, f"{I16}// s675: Q/K/V share one token-major quantize",
              "p_norm", I16, "p_quant0")
for w, dst, rows in [("wq", "q_c", "nq * d"), ("wk", "k_c", "nkv * d"),
                     ("wv", "v_c", "nkv * d")]:
    s = seg_start(s, f"{I16}matmat_any(arena_opt, &store, &fb, lw.{w}, &at, &tm, t_count, &mut out_c);",
                  "p_quant" if w == "wq" else "p_transpose", I16, f"p_mm_{w}")
    s = seg_start(s, f"{I16}transpose_rt(&out_c, &mut {dst}, {rows}, t_count, n);",
                  "p_mm", I16, f"p_tr_{w}")
# qk -> attn
s = seg_start(s, f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    let pos_t = chunk_start + t;\n{I16}    qk_norm_rope_kv(",
              "p_transpose", I16, "p_qk0")
s = seg_start(s, f"{I16}// v6: attention phase over the filled chunk KV.",
              "p_qk", I16, "p_attn0")
# attn -> quant(wo) -> mm -> resid -> norm(ffn) -> quant -> gate/up
s = seg_start(s, f"{I16}if vnni_pre_ok(lw.wo, t_count) {{",
              "p_attn", I16, "p_quant_wo")
s = seg_start(s, f"{I16}matmat_any(arena_opt, &store, &fb, lw.wo, &at, &tm, t_count, &mut out_c);",
              "p_quant", I16, "p_mm_wo")
s = rep(s, f"{I16}let mut i = 0; // reused by SiLU/down/last-chunk below\n{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);",
        E("p_mm", I16) + f"{I16}let mut i = 0; // reused by SiLU/down/last-chunk below\n"
        + T(I16) + f"{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);\n"
        + E("p_resid", I16).rstrip("\n"), "p_resid_wo")
s = rep(s, f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,",
        T(I16) + f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    rmsnorm_into(&xc[t * h..(t + 1) * h], &lw.ffn_norm,",
        "p_norm_ffn")
s = seg_start(s, f"{I16}// s675+s601: gate/up share one quantize.",
              "p_norm", I16, "p_quant_ffn")
for w, dst in [("wgate", "gate_c"), ("wup", "act_c")]:
    s = seg_start(s, f"{I16}matmat_any(arena_opt, &store, &fb, lw.{w}, &at, &tm, t_count, &mut out_c);",
                  "p_quant" if w == "wgate" else "p_transpose", I16, f"p_mm_{w}")
    s = seg_start(s, f"{I16}transpose_rt(&out_c, &mut {dst}, ffn, t_count, n);",
                  "p_mm", I16, f"p_tr_{w}")
# silu -> quant(down) -> mm -> resid
s = seg_start(s, f"{I16}t = 0;\n{I16}while t < n {{\n{I16}    i = 0;\n{I16}    while i < ffn {{",
              "p_transpose", I16, "p_silu0")
s = seg_start(s, f"{I16}if vnni_pre_ok(lw.wdown, t_count) {{",
              "p_silu", I16, "p_quant_down")
s = seg_start(s, f"{I16}matmat_any(arena_opt, &store, &fb, lw.wdown, &at, &tm, t_count, &mut out_c);",
              "p_quant", I16, "p_mm_down")
s = rep(s, f"{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);\n{I16}li += 1;",
        E("p_mm", I16) + T(I16)
        + f"{I16}resid_add_rt(&out_c, &mut xc, h, t_count, n);\n"
        + E("p_resid", I16) + f"{I16}li += 1;", "p_resid_down")
# final
s = rep(s, f"{I12}let last_chunk = chunk_start + n >= prompt.len();",
        T(I12) + f"{I12}let last_chunk = chunk_start + n >= prompt.len();", "p_final0")
s = rep(s, f"{I12}let chunk_ns = t_chunk.elapsed().as_nanos();",
        E("p_final", I12) + f"{I12}let chunk_ns = t_chunk.elapsed().as_nanos();", "p_final1")
# snapshot after prefill
s = rep(s, '    print_rss("after_prefill");',
        '    print_rss("after_prefill");\n'
        '    prof_tu_pre_bsum = unsafe { vnni_prof_prefill(0) };\n'
        '    prof_tu_pre_body = unsafe { vnni_prof_prefill(1) };\n'
        '    prof_tu_pre_calls = unsafe { vnni_prof_prefill(2) };\n'
        '    prof_tu_dec_head0 = unsafe { vnni_prof_decode(0) };\n'
        '    prof_tu_dec_body0 = unsafe { vnni_prof_decode(1) };\n'
        '    prof_tu_dec_calls0 = unsafe { vnni_prof_decode(2) };', "snap")

I8 = " " * 8
# --- decode ---
s = line(s, f"{I8}embed_any(&store, &fb, emb, tok_id, &mut x);",
         "d_embed", I8, "d_embed")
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
s = rep(s, f"{I12}qk_norm_rope_kv(&mut q, &mut k, &v,",
        T(I12) + f"{I12}qk_norm_rope_kv(&mut q, &mut k, &v,", "d_qk0")
s = seg_start(s, f"{I12}let mut j = 0; // scalar-attn fallback below reuses j",
              "d_qk", I12, "d_attn0")
# wo: split matvec_rep into its exact quantize+matvec_q_rep calls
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
# head: norm_quant, then mv_head segment until sample branch
old = f"""{I12}rmsnorm_quant_fused(&x, &output_norm, &mut hn, h, cfg.eps,
{I12}                    &mut acts, &mut qstats);"""
new = T(I12) + old + "\n" + E("d_norm_quant", I12) + T(I12).rstrip("\n")
s = rep(s, old, new, "d_head0")
s = seg_start(s, f"{I12}if temp <= 0.0 && !debug {{\n{I12}    if !fused {{",
              "d_mv_head", I12, "d_sample0")
s = rep(s, f"{I12}}}\n{I8}}}\n{I8}let step_ns = t_step.elapsed().as_nanos();",
        f"{I12}}}\n" + E("d_sample", I12)
        + f"{I8}}}\n{I8}let step_ns = t_step.elapsed().as_nanos();",
        "d_sample1")
prints = "".join(f'    println!("prof p {n} ns={{}}", prof.p_{n});\n' for n in P)
prints += "".join(f'    println!("prof d {n} ns={{}}", prof.d_{n});\n' for n in D)
prints += ('    println!("prof tu_prefill bsum_ns={} body_ns={} calls={}",\n'
           '             prof_tu_pre_bsum, prof_tu_pre_body, prof_tu_pre_calls);\n'
           '    println!("prof tu_decode head_ns={} body_ns={} calls={}",\n'
           '             unsafe { vnni_prof_decode(0) } - prof_tu_dec_head0,\n'
           '             unsafe { vnni_prof_decode(1) } - prof_tu_dec_body0,\n'
           '             unsafe { vnni_prof_decode(2) } - prof_tu_dec_calls0);\n'
           '    println!("prof meta prefill_ns={} decode_ns={} decode_steps={}",\n'
           '             prefill_ns, decode_ns, decode_steps);\n')
s = rep(s, '    println!("done gen={}", generated.len());',
        prints + '    println!("done gen={}", generated.len());', "print")
open(os.path.join(HERE, "engine_profile.rt"), "w").write(s)
print("engine_profile.rt ok")

PRE = ('#include <time.h>\nstatic long long prof_a, prof_b, prof_calls;\n'
       'static long long prof_now(void){struct timespec ts;'
       'clock_gettime(CLOCK_MONOTONIC,&ts);'
       'return (long long)ts.tv_sec*1000000000LL+ts.tv_nsec;}\n')
c = open(os.path.join(SRC, "vnni_prefill.c")).read()
c = rep(c, '#include <string.h>', '#include <string.h>\n' + PRE +
        'long long vnni_prof_prefill(int k){return k==0?prof_a:k==1?prof_b:prof_calls;}\n',
        "tu_pre_head")
# lane macro bsum-recompute split
c = rep(c, "    int bsum[B][64][16]; /* blocks<=64 checked by caller */            \\\n"
           "    if (!bsums)                                                        \\",
        "    int bsum[B][64][16]; /* blocks<=64 checked by caller */            \\\n"
        "    long long _pt0 = prof_now();                                       \\\n"
        "    if (!bsums)                                                        \\", "tu_pre_t0")
c = rep(c, "          bsum[b][blk][j] = s;                                         \\\n"
           "        }                                                              \\\n"
           "    for (int g = 0; g < m->rows / 16; g++) {",
        "          bsum[b][blk][j] = s;                                         \\\n"
        "        }                                                              \\\n"
        "    prof_a += prof_now() - _pt0;                                       \\\n"
        "    for (int g = 0; g < m->rows / 16; g++) {", "tu_pre_t1")
# entry total
c = rep(c, """int vnni_prefill_matmat_bs(VnniPfMat *m, const int8_t *qs,
                           const float *ad,
                           const int16_t *bsums, int T,
                           float *out) {
  if (!m || !qs || !ad || !out || T < 1 || m->blocks > 64)
    return -1;""",
        """int vnni_prefill_matmat_bs(VnniPfMat *m, const int8_t *qs,
                           const float *ad,
                           const int16_t *bsums, int T,
                           float *out) {
  long long _et0 = prof_now(); prof_calls++;
  if (!m || !qs || !ad || !out || T < 1 || m->blocks > 64)
    return -1;""", "tu_pre_entry")
# two exits: pad rung return 0; final return 0 before matmat wrapper
c = rep(c, "             (size_t)rem * 4);\n    return 0;\n  }",
        "             (size_t)rem * 4);\n    prof_b += prof_now() - _et0; return 0;\n  }",
        "tu_pre_exit_pad")
c = rep(c, "  if (rem >= 1) lane1(m, qs, ad, bsums, T, tb, out);\n  return 0;\n}",
        "  if (rem >= 1) lane1(m, qs, ad, bsums, T, tb, out);\n"
        "  prof_b += prof_now() - _et0; return 0;\n}", "tu_pre_exit")
open(os.path.join(HERE, "vnni_prefill_prof.c"), "w").write(c)
print("vnni_prefill_prof.c ok")

c = open(os.path.join(SRC, "vnni_decode.c")).read()
c = rep(c, '#include <string.h>', '#include <string.h>\n' + PRE +
        'long long vnni_prof_decode(int k){return k==0?prof_a:k==1?prof_b:prof_calls;}\n',
        "tu_dec_head")
c = rep(c, """int vnni_matvec_q8k(VnniMat *m, const VnniQ8k *acts, float *out) {
  if (!out || !q8k_args_ok(m, acts)) return -1;
  matvec512_q8k(m, acts, out, NULL);
  return 0;
}""",
        """int vnni_matvec_q8k(VnniMat *m, const VnniQ8k *acts, float *out) {
  if (!out || !q8k_args_ok(m, acts)) return -1;
  long long _t0 = prof_now(); prof_calls++;
  matvec512_q8k(m, acts, out, NULL);
  prof_b += prof_now() - _t0;
  return 0;
}""", "tu_dec_mv")
c = rep(c, """int vnni_argmax_q8k(VnniMat *m, const VnniQ8k *acts,
                    const float *bias) {
  if (!bias || !q8k_args_ok(m, acts)) return -1;
  return matvec512_q8k(m, acts, NULL, bias);
}""",
        """int vnni_argmax_q8k(VnniMat *m, const VnniQ8k *acts,
                    const float *bias) {
  if (!bias || !q8k_args_ok(m, acts)) return -1;
  long long _t0 = prof_now(); prof_calls++;
  int _r = matvec512_q8k(m, acts, NULL, bias);
  prof_a += prof_now() - _t0;
  return _r;
}""", "tu_dec_head_entry")
open(os.path.join(HERE, "vnni_decode_prof.c"), "w").write(c)
print("vnni_decode_prof.c ok")
