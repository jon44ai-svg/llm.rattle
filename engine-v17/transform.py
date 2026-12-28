#!/usr/bin/env python3
"""engine-v17 = engine-v15 + two validated slices. Anchor-asserted.

1. Decode attention GQA pair_fused (perf-attention-next recipe):
   attn_prefill_pair adapted to a single token as
   attn_decode_pair, dispatched from attn_decode_simd when
   group==2 (per-head fallback unchanged for group!=2).
   The two GQA heads share each K/V load; per-head arithmetic
   order identical to v15 decode (4-acc SIMD dot, scalar
   softmax, 8-acc weighted-V); scalar_dot (--attn w) keeps
   exact-order per-head dots with the K element shared, as in
   prefill pair. Fused divide: the probs[s] /= denom pass is
   deleted and probs[s]/denom (same f32 division) is splatted
   in the V loop. Bit-identical by construction; prototype
   paired 1.193 ctx128 / 1.204 ctx512 / 1.169 ctx2048 [VM t1].
   NO FMA variant (numerics change, not shipped here).
   Signature: attn_decode_simd gains scores_b/probs_b; the
   caller already allocates both (for prefill). No new
   allocation, no layout change.
2. Think-token mask fix (qa-thinkfix): thread
   tok.think_start/think_end (151667/151668) into
   generatable/build_mask alongside the stops, so --think can
   generate <think>/</think>. No other special unmasked.

Gate: build.log zero 'simplify' refusal notes (check.py);
bit-identical vs v15 on empty-think/pp128 trajectories
(gen_sha 6f9867799d6f, --attn w checksum unchanged);
Q3 --think --gen 8 first gen id == 151667.
"""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V15 = os.path.join(HERE, "..", "archive", "engine-v15", "engine.rt")
OUT = os.path.join(HERE, "engine.rt")


def sub1(src, old, new, what):
    assert src.count(old) == 1, (what, src.count(old))
    return src.replace(old, new, 1)


def make_decode_pair(src):
    """Extract attn_prefill_pair, adapt to single-token decode."""
    start = src.index("/// Chunk prefill attention, d==128, group==2:")
    end = src.index("/// Chunk prefill attention dispatch", start)
    pair = src[start:end]
    assert pair.count("fn attn_prefill_pair(") == 1
    # Body inside the t loop: from kv decl to before `t += 1;`.
    b0 = pair.index("        let mut kv = 0;\n")
    b1 = pair.index("        t += 1;\n")
    body = pair[b0:b1]
    lines = []
    for ln in body.splitlines(keepends=True):
        if ln.strip():
            assert ln.startswith("    "), repr(ln)
            ln = ln[4:]
        lines.append(ln)
    body = "".join(lines)
    body = sub1(body, "let qb = t * nq * d + (2 * kv) * d;",
                "let qb = (2 * kv) * d;", "qb single-token")
    body = body.replace("q_c[", "q[").replace("attn_c[", "attn[")
    # Fused divide: delete the probs/=denom pass.
    body = sub1(body, """        s = 0;
        while s <= pos {
            probs[s] = probs[s] / denom;
            probs_b[s] = probs_b[s] / denom_b;
            s += 1;
        }
""", "", "delete probs-divide pass")
    body = sub1(body,
                "let pa = Simd::<f32, 16>::splat(probs[s]);",
                "let pa = Simd::<f32, 16>::splat(probs[s] / denom);",
                "fused splat pa")
    body = sub1(body,
                "let pb = Simd::<f32, 16>::splat(probs_b[s]);",
                "let pb = Simd::<f32, 16>::splat(probs_b[s] / denom_b);",
                "fused splat pb")
    for bad in ("q_c", "attn_c", "chunk_start", "t * nq",
                "probs[s] = probs[s] / denom", "mul_add"):
        assert bad not in body, bad
    # scalar_dot pair-shared exact-order dot must survive.
    assert body.count("let kval = kcache[kb + i];") == 1
    assert body.count("dot += q[qb + i] * kval;") == 1
    assert body.count("dot_b += q[rb + i] * kval;") == 1
    header = """/// Decode attention, d==128, group==2 (v17 pair_fused):
/// attn_prefill_pair adapted to a single token -- per KV head
/// kv, query heads 2*kv / 2*kv+1 share each K/V vector load.
/// Per-head arithmetic identical to the attn_decode_simd
/// per-head loop (4-acc dot, scalar softmax, 8-acc weighted-V);
/// scalar_dot (--attn w) keeps exact dot order per head with
/// the K element shared. Fused divide: no probs/=denom pass,
/// probs[s]/denom (same f32 division) splatted in the V loop.
/// Bit-identical to v15 decode; no FMA.
fn attn_decode_pair(q: &[f32], kcache: &[f32], vcache: &[f32],
                    attn: &mut [f32], li: usize, nkv: usize,
                    cap: usize, pos: usize, scale: f32,
                    scores: &mut [f32], probs: &mut [f32],
                    scores_b: &mut [f32], probs_b: &mut [f32],
                    scalar_dot: bool) {
    let d = 128usize;
"""
    return header + body + "}\n\n"


def main():
    src = open(V15).read()
    v15_lines = len(src.splitlines())
    v15_sha = hashlib.sha256(src.encode()).hexdigest()
    assert "mul_add" not in src

    # ---- slice 1: decode pair_fused ----
    pair_fn = make_decode_pair(src)
    anchor = "/// SIMD f32 decode attention, d==128"
    src = sub1(src, anchor, pair_fn + anchor, "insert attn_decode_pair")
    assert src.count("fn attn_decode_pair(") == 1

    src = sub1(src, """fn attn_decode_simd(q: &[f32], kcache: &[f32], vcache: &[f32],
                    attn: &mut [f32], li: usize, nq: usize,
                    nkv: usize, group: usize, cap: usize, pos: usize,
                    scale: f32, scores: &mut [f32],
                    probs: &mut [f32], scalar_dot: bool) {
    let d = 128usize;
""", """fn attn_decode_simd(q: &[f32], kcache: &[f32], vcache: &[f32],
                    attn: &mut [f32], li: usize, nq: usize,
                    nkv: usize, group: usize, cap: usize, pos: usize,
                    scale: f32, scores: &mut [f32],
                    probs: &mut [f32], scores_b: &mut [f32],
                    probs_b: &mut [f32], scalar_dot: bool) {
    if group == 2 {
        attn_decode_pair(q, kcache, vcache, attn, li, nkv, cap,
                         pos, scale, scores, probs, scores_b,
                         probs_b, scalar_dot);
        return;
    }
    let d = 128usize;
""", "attn_decode_simd signature + group==2 dispatch")
    assert src.count("attn_decode_pair(q, kcache, vcache, attn, li, nkv, cap,") == 1

    src = sub1(src, """                attn_decode_simd(&q, &kcache, &vcache, &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs, attn_mode == 1);
""", """                attn_decode_simd(&q, &kcache, &vcache, &mut attn, li,
                                 nq, nkv, group, cap, pos, attn_scale,
                                 &mut scores, &mut probs,
                                 &mut scores_b, &mut probs_b,
                                 attn_mode == 1);
""", "attn_decode_simd caller scores_b/probs_b")

    # ---- slice 2: think-token mask fix (qa-thinkfix anchors) ----
    src = sub1(src, """/// Generatable = normal/unknown, plus the two stop ids. PAD /
/// unused / other control / user-defined ids are masked out, as
/// are ids at or beyond the tokenizer vocab.
fn generatable(kind: &[u8], id: usize, stop_a: usize,
               stop_b: usize) -> bool {
    if id == stop_a || id == stop_b {
        return true;
    }""", """/// Generatable = normal/unknown, plus the two stop ids and the
/// think pair (<think>/</think>, kind=user-defined but the model
/// must generate them in thinking mode). PAD / unused / other
/// control / other user-defined ids are masked out, as are ids
/// at or beyond the tokenizer vocab.
fn generatable(kind: &[u8], id: usize, stop_a: usize,
               stop_b: usize, think_start: usize,
               think_end: usize) -> bool {
    if id == stop_a || id == stop_b
        || id == think_start || id == think_end {
        return true;
    }""", "generatable think pair")

    src = sub1(src, """fn build_mask(kind: &[u8], vocab: usize, stop_a: usize,
              stop_b: usize) -> Vec<u8> {
    let mut mask: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < vocab {
        mask.push(if generatable(kind, i, stop_a, stop_b) { 1 } else { 0 });""",
               """fn build_mask(kind: &[u8], vocab: usize, stop_a: usize,
              stop_b: usize, think_start: usize,
              think_end: usize) -> Vec<u8> {
    let mut mask: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < vocab {
        mask.push(if generatable(kind, i, stop_a, stop_b,
                                 think_start, think_end) { 1 } else { 0 });""",
               "build_mask think pair")

    src = sub1(src,
               "    let mask = build_mask(&tok.enc.kind, vocab, stop_a, stop_b);",
               "    let mask = build_mask(&tok.enc.kind, vocab, stop_a, stop_b,\n"
               "                          tok.think_start, tok.think_end);",
               "build_mask call site think pair")

    # ---- labelling only ----
    src = sub1(src, """// Engine-v15: engine-v14 + repack prefill slices (Q6
// matmat_rep_q6_n8 tile, perf-repack-q6n8 rep_q6_n8v;
// Q4 matmat_rep_q4 vector f32 epilogue). Same ops/
// association, bit-identical ids; orig-drop untouched.
// Base:""",
               """// Engine-v17: engine-v15 + decode attention GQA
// pair_fused (attn_decode_pair when group==2, fused
// probs/denom splat, bit-identical, no FMA) + think-token
// mask fix (think_start/think_end generatable). Base:""",
               "header v17")
    src = sub1(src, "// Usage: engine_v15 <file.gguf>",
               "// Usage: engine_v17 <file.gguf>", "usage comment v17")
    src = sub1(src, 'eprintln!("usage: engine_v15 <file.gguf>',
               'eprintln!("usage: engine_v17 <file.gguf>', "usage v17")
    src = sub1(src, 'println!("v15 attn={} debug={} chunk={} rope_table_bytes={}",',
               'println!("v17 attn={} debug={} chunk={} rope_table_bytes={}",',
               "banner v17")
    assert 'println!("v15' not in src and "engine_v15" not in src
    assert "mul_add" not in src

    with open(OUT, "w") as f:
        f.write(src)
    print(f"engine.rt written: {len(src.splitlines())} lines "
          f"(v15 {v15_lines}, pair fn {len(pair_fn.splitlines())} lines)")
    print(f"v15 sha256={v15_sha}")
    print(f"v17 sha256={hashlib.sha256(src.encode()).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
