#!/usr/bin/env python3
"""Deterministic synthetic qwen4exp GGUF fixture (s726, synthetic scale).

Weights come from the s115 f64 reference model
(archive/qwen4-synth-s115/model.py, imported read-only, default_config:
hidden=64 hc=4 layers=4 LLLF PLE layer 1 experts 8/2 vocab 128, with
two geometry overrides so ggml block divisibility holds at synthetic
scale: hc_low_rank=32 (Q8_0 hc_up ne[0]) and PLE heads_per=1 x
head_dim=32 (IQ4_NL ne[0]; ple_in still 64=hidden). Q4_K expert
tensors have ne[0]=64 < 256, so blocks span rows in the flat stream
(engine-synth precedent; the strict loader-qwen4 validator rejects
that ne[0] fence, real geometry has ne[0] a multiple of 256 — the
engine dequantises the flat stream, correct for both),
emitted with real tensor names/metadata in the separate real-file
type forms (loader-qwen4 contract): Q8_0 token_embd/output/HC-attn,
BF16 HC-ffn/output-HC/indexer/ssm_beta/ssm_alpha/ple_conv1d,
IQ4_NL per_layer_token_embd, Q4_K experts, F32 rest. Untied
output.weight is a copy of the embedding (s115 head is tied), so the
all-F32 variant must reproduce s115 logits up to f32 rounding.

Variants (same weights): --merged (merged tensor forms),
--all-f32, --no-ple, --dense-qsa (no compress_ratios metadata).
Quantizers: Q4_K copied from engine-synth/gen_gguf.py; Q8_0/BF16/
IQ4_NL plain round-to-nearest here (dequantized values are what the
oracle/engine must agree on, exact by construction).

Usage: gen_fixture.py [out.gguf] [--merged] [--all-f32] [--no-ple]
       [--dense-qsa]
"""
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "archive", "qwen4-synth-s115"))
import model as s115  # noqa: E402

ALIGN = 32
F32, Q8_0, Q4_K, BF16, IQ4_NL = 0, 8, 12, 30, 20
U32, F32_M, BOOL, STR, ARR, U64 = 4, 6, 7, 8, 9, 10
IQ4_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10,
              1, 13, 25, 38, 53, 69, 89, 113]  # ggml kvalues_iq4nl


def f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def quantize_q8_0(w):
    assert len(w) % 32 == 0
    out = bytearray()
    for b in range(len(w) // 32):
        blk = w[b * 32:(b + 1) * 32]
        d = f16(max(abs(v) for v in blk) / 127.0) or f16(1.0)
        out += struct.pack("<e", d)
        out += bytes((max(-127, min(127, round(v / d))) & 0xFF) for v in blk)
    return bytes(out)


def quantize_bf16(w):
    out = bytearray()
    for v in w:
        bits = struct.unpack("<I", struct.pack("<f", v))[0]
        # round to nearest even on the dropped 16 bits
        bits += 0x7FFF + ((bits >> 16) & 1)
        out += struct.pack("<H", (bits >> 16) & 0xFFFF)
    return bytes(out)


def quantize_iq4_nl(w):
    assert len(w) % 32 == 0
    out = bytearray()
    for b in range(len(w) // 32):
        blk = w[b * 32:(b + 1) * 32]
        d = f16(max(-min(blk) / 127.0, max(blk) / 113.0)) or f16(1.0)
        nib = [min(range(16), key=lambda i: abs(IQ4_VALUES[i] * d - v))
               for v in blk]
        out += struct.pack("<e", d)
        out += bytes(nib[j] | (nib[j + 16] << 4) for j in range(16))
    return bytes(out)


def pack_scales(scales, mins):
    """Inverse of ggml get_scale_min_k4 (from engine-synth/gen_gguf.py)."""
    p = bytearray(12)
    for j in range(4):
        p[j] = (scales[j] & 63) | ((scales[j + 4] >> 4) << 6)
        p[j + 4] = (mins[j] & 63) | ((mins[j + 4] >> 4) << 6)
        p[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4)
    return bytes(p)


def quantize_q4k(w):
    """Flat list (len % 256 == 0) -> Q4_K bytes (engine-synth quantizer)."""
    assert len(w) % 256 == 0
    out = bytearray()
    for b in range(len(w) // 256):
        blk = w[b * 256:(b + 1) * 256]
        steps, offsets = [], []
        for j in range(8):
            sub = blk[j * 32:(j + 1) * 32]
            steps.append((max(sub) - min(sub)) / 15.0)
            offsets.append(-min(sub))
        d = f16(max(steps) / 63.0) if max(steps) > 0 else f16(1.0)
        dmin = f16(max(offsets) / 63.0) if max(offsets) > 0 else f16(1.0)
        scales, mins, nib = [], [], [0] * 256
        for j in range(8):
            sc = min(63, max(1, round(steps[j] / d))) if steps[j] > 0 else 0
            mn = min(63, max(0, round(offsets[j] / dmin))) if offsets[j] > 0 else 0
            scales.append(sc)
            mins.append(mn)
            for lane in range(32):
                if sc == 0:
                    u = 0
                else:
                    u = round((blk[j * 32 + lane] + dmin * mn) / (d * sc))
                    u = min(15, max(0, u))
                nib[j * 32 + lane] = u
        qs = bytearray(128)
        for i, u in enumerate(nib):
            byte = 32 * (i // 64) + (i % 32)
            if i % 64 < 32:
                qs[byte] |= u
            else:
                qs[byte] |= u << 4
        out += struct.pack("<ee", d, dmin) + pack_scales(scales, mins) + bytes(qs)
    return bytes(out)


QUANT = {F32: lambda w: struct.pack(f"<{len(w)}f", *w),
         Q8_0: quantize_q8_0, Q4_K: quantize_q4k,
         BF16: quantize_bf16, IQ4_NL: quantize_iq4_nl}


def flat(mat):
    return [v for row in mat for v in row]


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv_str(v):
    return struct.pack("<I", STR) + s(v)


def kv_u32(v):
    return struct.pack("<II", U32, v)


def kv_u16(v):
    return struct.pack("<IH", 2, v)


def kv_i32(v):
    return struct.pack("<Ii", 5, v)


def kv_f32(v):
    return struct.pack("<If", F32_M, v)


def kv_bool(v):
    return struct.pack("<IB", BOOL, 1 if v else 0)


def kv_arr(elem, vals):
    fmt = {U32: "<I", U64: "<Q", STR: None}[elem]
    body = b"".join(s(v) if elem == STR else struct.pack(fmt, v) for v in vals)
    return struct.pack("<IIQ", ARR, elem, len(vals)) + body


def metadata(c, m, ple=True, qsa=True):
    P = "qwen4exp."
    md = [
        ("general.architecture", kv_str("qwen4exp")),
        ("general.name", kv_str("qwen4-synth-s726")),
        ("general.alignment", kv_u32(ALIGN)),
        (P + "context_length", kv_u32(4096)),
        (P + "embedding_length", kv_u32(c["hidden"])),
        (P + "block_count", kv_u32(c["n_layer"])),
        # no feed_forward_length: real MoE files omit it (s681)
        (P + "attention.head_count", kv_u32(c["n_head"])),
        (P + "attention.head_count_kv", kv_u32(c["n_head_kv"])),
        (P + "attention.key_length", kv_u32(c["head_dim"])),
        (P + "attention.value_length", kv_u32(c["head_dim"])),
        (P + "attention.layer_norm_rms_epsilon", kv_f32(1e-6)),
        (P + "rope.freq_base", kv_f32(c["rope_base"])),
        (P + "rope.dimension_count", kv_u32(c["rope_dim"])),
        (P + "rope.dimension_sections", kv_arr(U32, list(c["rope_sections"]))),
        (P + "full_attention_interval", kv_u32(c["full_interval"])),
        (P + "ssm.conv_kernel", kv_u32(c["conv_k"])),
        (P + "ssm.inner_size", kv_u32(c["ssm_nv"] * c["ssm_d"])),
        (P + "ssm.state_size", kv_u32(c["ssm_d"])),
        (P + "ssm.time_step_rank", kv_u32(c["ssm_nv"])),
        (P + "ssm.group_count", kv_u32(c["ssm_nk"])),
        (P + "hyper_connection.count", kv_u32(c["hc"])),
        (P + "hyper_connection.low_rank", kv_u32(c["hc_low_rank"])),
        (P + "attention.indexer.head_count", kv_u32(c["indexer_heads"])),
        (P + "attention.indexer.key_length", kv_u32(c["indexer_dim"])),
        (P + "attention.indexer.top_k", kv_u32(c["indexer_top_k"])),
        (P + "expert_count", kv_u32(c["n_expert"])),
        (P + "expert_used_count", kv_u32(c["n_expert_used"])),
        (P + "expert_feed_forward_length", kv_u32(c["ffn_inter"])),
        (P + "expert_shared_feed_forward_length", kv_u32(c["shexp_inter"])),
    ]
    if qsa:
        ratios = [0 if s115.is_recurrent(c, i) else c["compress_ratio"]
                  for i in range(c["n_layer"])]
        md.append((P + "attention.compress_ratios", kv_arr(U32, ratios)))
    if ple:
        md += [
            (P + "ple.layers", kv_arr(U32, [c["ple_layer"]])),
            (P + "ple.ngram_size", kv_u32(c["ple_ngram"])),
            (P + "ple.heads_per_ngram", kv_u32(c["ple_heads_per"])),
            (P + "ple.conv_kernel", kv_u32(c["ple_conv_k"])),
            (P + "ple.eos_token_id", kv_u32(c["ple_eos"])),
            (P + "embedding_length_per_layer_input",
             kv_u32(c["ple_head_dim"])),
            (P + "ple.layer_multipliers", kv_arr(U64, m.ple_multipliers)),
            (P + "ple.head_offsets", kv_arr(U64, m.ple_offsets)),
            (P + "ple.head_vocab_sizes", kv_arr(U64, m.ple_vocab_sizes)),
        ]
    toks = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    toks += [f"t{i}" for i in range(len(toks), c["vocab"])]
    md += [
        ("tokenizer.ggml.model", kv_str("gpt2")),
        ("tokenizer.ggml.pre", kv_str("qwen4")),
        ("tokenizer.ggml.tokens", kv_arr(STR, toks)),
        ("tokenizer.ggml.bos_token_id", kv_u32(1)),
        ("tokenizer.ggml.eos_token_id", kv_u32(127)),  # synthetic eos; gen paths never hit it
        ("tokenizer.ggml.add_bos_token", kv_bool(False)),
    ]
    return md


def tensor_specs(c, m, merged=False, all_f32=False, ple=True):
    """(name, ggml dims ne[] innermost-first, type, flat weights)."""
    H, hc, lr = c["hidden"], c["hc"], c["hc_low_rank"]
    hcd = hc * H
    spec = []

    def add(name, dims, tid, w):
        assert math.prod(dims) == len(w), (name, dims, len(w))
        spec.append((name, dims, F32 if all_f32 else tid, w))

    def hc_block(prefix, blk, tid):
        add(prefix + "norm.weight", (hcd,), F32, flat(blk["norm"]))
        add(prefix + "up.weight", (lr, hcd), tid, flat(blk["up"]))
        if blk["inject"] is None:
            add(prefix + "down.weight", (hcd, lr), tid, flat(blk["down"]))
        elif merged:
            add(prefix + "down_inject.weight", (hcd, lr + hc), tid,
                flat(blk["down"]) + flat(blk["inject"]))
        else:
            add(prefix + "down.weight", (hcd, lr), tid, flat(blk["down"]))
            add(prefix + "inject.weight", (hcd, hc), tid, flat(blk["inject"]))

    add("token_embd.weight", (H, c["vocab"]), Q8_0, flat(m.tok_embd))
    add("output.weight", (H, c["vocab"]), Q8_0, flat(m.tok_embd))  # untied copy
    hc_block("output_hc_", m.hc_head, BF16)
    if ple:
        rows = len(m.ple_table)
        table = flat(m.ple_table)
        # pad to an even row count so IQ4_NL blocks (32) divide the total
        if (rows * c["ple_head_dim"]) % 32:
            table += [0.0] * c["ple_head_dim"]
            rows += 1
        add("per_layer_token_embd.weight", (c["ple_head_dim"], rows),
            IQ4_NL, table)
    nk, nv, d = c["ssm_nk"], c["ssm_nv"], c["ssm_d"]
    conv_dim = 2 * nk * d + nv * d
    nh, nkv, hd = c["n_head"], c["n_head_kv"], c["head_dim"]
    E, inter = c["n_expert"], c["ffn_inter"]
    for il, L in enumerate(m.layers):
        p = f"blk.{il}."
        hc_block(p + "hc_attn_", L["hc_attn"], Q8_0)
        hc_block(p + "hc_ffn_", L["hc_ffn"], BF16)
        if s115.is_recurrent(c, il):
            if merged:
                add(p + "attn_qkv_gate.weight", (H, conv_dim + nv * d), F32,
                    flat(L["wqkv"]) + flat(L["wz"]))
                add(p + "ssm_beta_alpha.weight", (H, 2 * nv), BF16,
                    flat(L["wbeta"]) + flat(L["walpha"]))
            else:
                add(p + "attn_qkv.weight", (H, conv_dim), F32, flat(L["wqkv"]))
                add(p + "attn_gate.weight", (H, nv * d), F32, flat(L["wz"]))
                add(p + "ssm_beta.weight", (H, nv), BF16, flat(L["wbeta"]))
                add(p + "ssm_alpha.weight", (H, nv), BF16, flat(L["walpha"]))
            add(p + "ssm_conv1d.weight", (c["conv_k"], conv_dim), F32,
                [L["conv_w"][k][ch] for ch in range(conv_dim)
                 for k in range(c["conv_k"])])
            add(p + "ssm_dt.bias", (nv,), F32, list(L["ssm_dt"]))
            add(p + "ssm_a", (nv,), F32, list(L["ssm_a"]))
            add(p + "ssm_norm.weight", (d,), F32, list(L["ssm_norm"]))
            add(p + "ssm_out.weight", (nv * d, H), F32, flat(L["ssm_out"]))
        else:
            if merged:
                add(p + "attn_qkv.weight",
                    (H, 2 * nh * hd + 2 * nkv * hd), F32,
                    flat(L["wq"]) + flat(L["wk"]) + flat(L["wv"]))
            else:
                add(p + "attn_q.weight", (H, 2 * nh * hd), F32, flat(L["wq"]))
                add(p + "attn_k.weight", (H, nkv * hd), F32, flat(L["wk"]))
                add(p + "attn_v.weight", (H, nkv * hd), F32, flat(L["wv"]))
            add(p + "attn_output.weight", (nh * hd, H), F32, flat(L["wo"]))
            add(p + "attn_q_norm.weight", (hd,), F32, list(L["q_norm"]))
            add(p + "attn_k_norm.weight", (hd,), F32, list(L["k_norm"]))
            add(p + "indexer.q_proj.weight",
                (H, c["indexer_heads"] * c["indexer_dim"]), BF16,
                flat(L["idx_q"]))
            add(p + "indexer.k_proj.weight", (H, c["indexer_dim"]), BF16,
                flat(L["idx_k"]))
            add(p + "indexer.q_norm.weight", (c["indexer_dim"],), F32,
                list(L["idx_q_norm"]))
            add(p + "indexer.k_norm.weight", (c["indexer_dim"],), F32,
                list(L["idx_k_norm"]))
        if ple and il == c["ple_layer"]:
            add(p + "ple_key.weight", (H, hcd), F32, flat(L["ple_key"]))
            add(p + "ple_value.weight", (H, H), F32, flat(L["ple_value"]))
            for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                add(p + nm + ".weight", (hcd,), F32, flat(L[nm]))
            add(p + "ple_conv1d.weight", (c["ple_conv_k"], 1, hcd), BF16,
                [L["ple_conv_w"][k][ch] for ch in range(hcd)
                 for k in range(c["ple_conv_k"])])
        add(p + "ffn_gate_inp.weight", (H, E), F32, flat(L["router"]))
        if merged:
            add(p + "ffn_gate_up_exps.weight", (H, 2 * inter, E), Q4_K,
                [v for e in L["experts"]
                 for v in flat(e["gate"]) + flat(e["up"])])
        else:
            add(p + "ffn_gate_exps.weight", (H, inter, E), Q4_K,
                [v for e in L["experts"] for v in flat(e["gate"])])
            add(p + "ffn_up_exps.weight", (H, inter, E), Q4_K,
                [v for e in L["experts"] for v in flat(e["up"])])
        add(p + "ffn_down_exps.weight", (inter, H, E), Q4_K,
            [v for e in L["experts"] for v in flat(e["down"])])
        add(p + "ffn_gate_inp_shexp.weight", (H,), F32, list(L["shexp_gate"][0]))
        add(p + "ffn_gate_shexp.weight", (H, c["shexp_inter"]), F32,
            flat(L["shexp"]["gate"]))
        add(p + "ffn_up_shexp.weight", (H, c["shexp_inter"]), F32,
            flat(L["shexp"]["up"]))
        add(p + "ffn_down_shexp.weight", (c["shexp_inter"], H), F32,
            flat(L["shexp"]["down"]))
    return spec


def build(merged=False, all_f32=False, ple=True, qsa=True):
    m = s115.Model(dict(hc_low_rank=32, ple_heads_per=1, ple_head_dim=32))
    c = m.c
    meta = metadata(c, m, ple=ple, qsa=qsa)
    spec = tensor_specs(c, m, merged=merged, all_f32=all_f32, ple=ple)
    infos, blobs, offset = b"", [], 0
    for name, dims, tid, w in spec:
        data = QUANT[tid](w)
        blobs.append((offset, data))
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset = (offset + len(data) + ALIGN - 1) // ALIGN * ALIGN
    header = (b"GGUF" + struct.pack("<IQQ", 3, len(spec), len(meta))
              + b"".join(s(k) + v for k, v in meta) + infos)
    data_start = (len(header) + ALIGN - 1) // ALIGN * ALIGN
    body = bytearray(offset)
    for off, data in blobs:
        body[off:off + len(data)] = data
    return header + b"\x00" * (data_start - len(header)) + bytes(body), data_start


def main():
    out = os.path.join(HERE, "synthetic-qwen4.gguf")
    kw = {}
    for a in sys.argv[1:]:
        if a == "--merged":
            kw["merged"] = True
        elif a == "--all-f32":
            kw["all_f32"] = True
        elif a == "--no-ple":
            kw["ple"] = False
        elif a == "--dense-qsa":
            kw["qsa"] = False
        else:
            out = a
    data, data_start = build(**kw)
    with open(out, "wb") as f:
        f.write(data)
    print(f"wrote {out} bytes={len(data)} data_start={data_start} {kw}")


if __name__ == "__main__":
    main()
