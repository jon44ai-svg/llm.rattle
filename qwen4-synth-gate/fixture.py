#!/usr/bin/env python3
"""s727 fixture writer + dequantized-weight reference for qwen4exp.

Weights: archive/qwen4-synth-s115/model.py Model(default_config,
seed 115), imported read-only, exported as GGUF under real qwen4exp
tensor names/metadata (separate real-file forms; ssm_beta_alpha
merged as in the real file). Type pattern + forced deviations are
documented in README.md (experts Q8_0 not Q4_K, PLE table F32 not
IQ4_NL, non-expert matvec Q8_0, HC norms F32, untied output).

Reference logits are computed from DEQUANTIZED fixture weights with
the s115 forward (f64), so candidate comparison is exact-up-to-f32.

Usage: python3 -I qwen4-synth-gate/fixture.py [out.gguf]
Writes fixture.gguf + reference.json next to this file by default.
Stdlib only. Synthetic gate, not real-model support, no speed claim.
"""
import hashlib
import importlib.util
import json
import math
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

F32, Q8_0, Q4_K, BF16, IQ4_NL = 0, 8, 12, 30, 20
TYPE_NAME = {F32: "F32", Q8_0: "Q8_0", Q4_K: "Q4_K", BF16: "BF16",
             IQ4_NL: "IQ4_NL"}
BLOCK = {F32: (1, 4), Q8_0: (32, 34), Q4_K: (256, 144), BF16: (1, 2),
         IQ4_NL: (32, 18)}
ALIGN = 32
PROMPTS = [([2, 10, 20, 30], 16), ([2, 7, 99, 5, 64, 1], 16)]
TOL_MAX_DLOGIT = 1e-3  # see README tolerance justification


def load_s115():
    path = os.path.join(REPO, "archive", "qwen4-synth-s115", "model.py")
    spec = importlib.util.spec_from_file_location("qwen4_synth_s115", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- quantizers (ggml layouts; dequant is the exact inverse read) ----
def _f16(x):
    return struct.unpack("<e", struct.pack("<e", x))[0]


def quantize(tid, w):
    """Flat float list (len % block == 0) -> ggml bytes."""
    if tid == F32:
        return struct.pack("<%df" % len(w), *w)
    if tid == BF16:  # round-to-nearest-even on f32 bits
        out = bytearray()
        for x in w:
            bits = struct.unpack("<I", struct.pack("<f", x))[0]
            bits += 0x7FFF + ((bits >> 16) & 1)
            out += struct.pack("<H", (bits >> 16) & 0xFFFF)
        return bytes(out)
    if tid == Q8_0:
        assert len(w) % 32 == 0
        out = bytearray()
        for b in range(0, len(w), 32):
            blk = w[b:b + 32]
            d = _f16(max(abs(v) for v in blk) / 127.0) or _f16(1.0)
            out += struct.pack("<e", d)
            out += bytes((max(-127, min(127, round(v / d))) & 0xFF)
                         for v in blk)
        return bytes(out)
    if tid == IQ4_NL:
        assert len(w) % 32 == 0
        out = bytearray()
        for b in range(0, len(w), 32):
            blk = w[b:b + 32]
            d = _f16(max(abs(v) for v in blk) / 113.0) or _f16(1.0)
            nib = [min(range(16), key=lambda i: abs(IQ4_KVALUES[i] - v / d))
                   for v in blk]
            out += struct.pack("<e", d)
            out += bytes(nib[i] | (nib[i + 16] << 4) for i in range(16))
        return bytes(out)
    if tid == Q4_K:
        # Plain min/max quantizer, layout per ggml dequantize_row_q4_K
        # (same scheme as engine-synth/gen_gguf.py, attributed there).
        assert len(w) % 256 == 0
        out = bytearray()
        for b in range(0, len(w), 256):
            blk = w[b:b + 256]
            steps = [(max(blk[j * 32:(j + 1) * 32])
                      - min(blk[j * 32:(j + 1) * 32])) / 15.0
                     for j in range(8)]
            offsets = [-min(blk[j * 32:(j + 1) * 32]) for j in range(8)]
            d = _f16(max(steps) / 63.0) if max(steps) > 0 else _f16(1.0)
            dmin = (_f16(max(offsets) / 63.0)
                    if max(offsets) > 0 else _f16(1.0))
            scales, mins, nib = [], [], [0] * 256
            for j in range(8):
                sc = (min(63, max(1, round(steps[j] / d)))
                      if steps[j] > 0 else 0)
                mn = (min(63, max(0, round(offsets[j] / dmin)))
                      if offsets[j] > 0 else 0)
                scales.append(sc)
                mins.append(mn)
                for lane in range(32):
                    if sc:
                        u = round((blk[j * 32 + lane] + dmin * mn)
                                  / (d * sc))
                        nib[j * 32 + lane] = min(15, max(0, u))
            qs = bytearray(128)
            for i, u in enumerate(nib):
                byte = 32 * (i // 64) + (i % 32)
                qs[byte] |= u if i % 64 < 32 else u << 4
            out += struct.pack("<ee", d, dmin)
            out += _pack_scales_k4(scales, mins)
            out += bytes(qs)
        return bytes(out)
    raise ValueError(f"quantize: unsupported type {tid}")


IQ4_KVALUES = [-127, -104, -83, -65, -49, -35, -22, -10,
               1, 13, 25, 38, 53, 69, 89, 113]


def _pack_scales_k4(scales, mins):
    """Inverse of ggml get_scale_min_k4 (engine-synth/gen_gguf.py)."""
    p = bytearray(12)
    for j in range(4):
        p[j] = (scales[j] & 63) | ((scales[j + 4] >> 4) << 6)
        p[j + 4] = (mins[j] & 63) | ((mins[j + 4] >> 4) << 6)
        p[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4)
    return bytes(p)


def _scale_min_k4(packed, j):
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    return ((packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4))


def dequantize(tid, data, n):
    """ggml bytes -> flat float list of length n (exact stored values)."""
    be, bb = BLOCK[tid]
    assert n % be == 0 and len(data) == n // be * bb, (tid, n, len(data))
    if tid == F32:
        return list(struct.unpack("<%df" % n, data))
    if tid == BF16:
        return [struct.unpack("<f", struct.pack("<I", h << 16))[0]
                for h in struct.unpack("<%dH" % n, data)]
    out = [0.0] * n
    if tid == Q8_0:
        for b in range(n // 32):
            blk = data[b * 34:(b + 1) * 34]
            d = struct.unpack("<e", blk[:2])[0]
            for i in range(32):
                q = blk[2 + i] - 256 if blk[2 + i] >= 128 else blk[2 + i]
                out[b * 32 + i] = d * q
    elif tid == IQ4_NL:
        for b in range(n // 32):
            blk = data[b * 18:(b + 1) * 18]
            d = struct.unpack("<e", blk[:2])[0]
            for i in range(16):
                out[b * 32 + i] = d * IQ4_KVALUES[blk[2 + i] & 0x0F]
                out[b * 32 + i + 16] = d * IQ4_KVALUES[blk[2 + i] >> 4]
    elif tid == Q4_K:
        for b in range(n // 256):
            blk = data[b * 144:(b + 1) * 144]
            d, dmin = struct.unpack("<ee", blk[:4])
            for j in range(8):
                sc, mn = _scale_min_k4(blk[4:16], j)
                for lane in range(32):
                    i = 32 * j + lane
                    byte = blk[16 + 32 * (i // 64) + (i % 32)]
                    u = (byte & 0x0F) if i % 64 < 32 else (byte >> 4)
                    out[b * 256 + i] = d * sc * u - dmin * mn
    else:
        raise ValueError(f"dequantize: unsupported type {tid}")
    return out


# ---- tensor mapping: s115 weights -> (name, dims, type, flat, assign)
def _flat_mat(m):
    return [v for row in m for v in row]


def _mat(flat, rows, cols):
    return [flat[r * cols:(r + 1) * cols] for r in range(rows)]


def build_tensors(model):
    """Returns (tensors, output_w). Each tensor: dict with name/dims/
    type/flat (gguf order, ne[0] fastest) and assign(flat) writing the
    dequantized values back into `model` for the reference forward."""
    c = model.c
    H, hc, lr = c["hidden"], c["hc"], c["hc_low_rank"]
    hcd = hc * H
    tensors = []

    def add(name, dims, tid, flat, assign):
        n = 1
        for d in dims:
            n *= d
        assert len(flat) == n, (name, dims, len(flat))
        assert dims[0] % BLOCK[tid][0] == 0, (name, dims, TYPE_NAME[tid])
        tensors.append(dict(name=name, dims=dims, type=tid, flat=flat,
                            assign=assign))

    def add_mat(name, m, tid, assign):
        add(name, (len(m[0]), len(m)), tid, _flat_mat(m),
            lambda f, a=assign, r=len(m), col=len(m[0]): a(_mat(f, r, col)))

    def add_vec(name, v, tid, assign):
        add(name, (len(v),), tid, list(v), assign)

    def hc_module(prefix, w):
        # norm flat [hc_dim] stream-major (real-file form), F32 fence
        add(prefix + "_norm.weight", (hcd,), F32,
            [v for s in range(hc) for v in w["norm"][s]],
            lambda f, w=w: w.__setitem__(
                "norm", [f[s * H:(s + 1) * H] for s in range(hc)]))
        add_mat(prefix + "_down.weight", w["down"], BF16,
                lambda m, w=w: w.__setitem__("down", m))
        add_mat(prefix + "_up.weight", w["up"], BF16,
                lambda m, w=w: w.__setitem__("up", m))
        if w["inject"] is not None:
            add_mat(prefix + "_inject.weight", w["inject"], BF16,
                    lambda m, w=w: w.__setitem__("inject", m))

    add_mat("token_embd.weight", model.tok_embd, Q8_0,
            lambda m: setattr(model, "tok_embd", m))
    # Untied output (deviation 5): Random(116), gauss 0.2 like tok_embd.
    rng = random.Random(c["seed"] + 1)
    output_w = [[rng.gauss(0.0, 0.2) for _ in range(H)]
                for _ in range(c["vocab"])]
    add_mat("output.weight", output_w, Q8_0,
            lambda m: setattr(model, "output_w", m))
    hc_module("output_hc", model.hc_head)
    add_mat("per_layer_token_embd.weight", model.ple_table, F32,
            lambda m: setattr(model, "ple_table", m))

    for il, L in enumerate(model.layers):
        p = f"blk.{il}."
        hc_module(p + "hc_attn", L["hc_attn"])
        hc_module(p + "hc_ffn", L["hc_ffn"])
        if "wqkv" in L:  # linear / gated delta net
            add_mat(p + "attn_qkv.weight", L["wqkv"], Q8_0,
                    lambda m, L=L: L.__setitem__("wqkv", m))
            add_mat(p + "attn_gate.weight", L["wz"], Q8_0,
                    lambda m, L=L: L.__setitem__("wz", m))
            # ssm_beta_alpha merged, beta rows then alpha rows, BF16
            nv = c["ssm_nv"]
            add(p + "ssm_beta_alpha.weight", (H, 2 * nv), BF16,
                _flat_mat(L["wbeta"]) + _flat_mat(L["walpha"]),
                lambda f, L=L, nv=nv: (L.__setitem__("wbeta",
                                        _mat(f[:nv * H], nv, H)),
                                        L.__setitem__("walpha",
                                        _mat(f[nv * H:], nv, H))))
            conv_dim = len(L["conv_w"][0])
            add(p + "ssm_conv1d.weight", (c["conv_k"], conv_dim), F32,
                [L["conv_w"][k][ch] for ch in range(conv_dim)
                 for k in range(c["conv_k"])],
                lambda f, L=L, cd=conv_dim: L.__setitem__("conv_w",
                    [[f[ch * c["conv_k"] + k] for ch in range(cd)]
                     for k in range(c["conv_k"])]))
            add_vec(p + "ssm_dt.bias", L["ssm_dt"], F32,
                    lambda v, L=L: L.__setitem__("ssm_dt", v))
            add_vec(p + "ssm_a", L["ssm_a"], F32,
                    lambda v, L=L: L.__setitem__("ssm_a", v))
            add_vec(p + "ssm_norm.weight", L["ssm_norm"], F32,
                    lambda v, L=L: L.__setitem__("ssm_norm", v))
            add_mat(p + "ssm_out.weight", L["ssm_out"], Q8_0,
                    lambda m, L=L: L.__setitem__("ssm_out", m))
        else:  # full attention + QSA indexer
            add_mat(p + "attn_q.weight", L["wq"], Q8_0,
                    lambda m, L=L: L.__setitem__("wq", m))
            add_mat(p + "attn_k.weight", L["wk"], Q8_0,
                    lambda m, L=L: L.__setitem__("wk", m))
            add_mat(p + "attn_v.weight", L["wv"], Q8_0,
                    lambda m, L=L: L.__setitem__("wv", m))
            add_mat(p + "attn_output.weight", L["wo"], Q8_0,
                    lambda m, L=L: L.__setitem__("wo", m))
            add_vec(p + "attn_q_norm.weight", L["q_norm"], F32,
                    lambda v, L=L: L.__setitem__("q_norm", v))
            add_vec(p + "attn_k_norm.weight", L["k_norm"], F32,
                    lambda v, L=L: L.__setitem__("k_norm", v))
            add_mat(p + "indexer.q_proj.weight", L["idx_q"], BF16,
                    lambda m, L=L: L.__setitem__("idx_q", m))
            add_mat(p + "indexer.k_proj.weight", L["idx_k"], BF16,
                    lambda m, L=L: L.__setitem__("idx_k", m))
            add_vec(p + "indexer.q_norm.weight", L["idx_q_norm"], F32,
                    lambda v, L=L: L.__setitem__("idx_q_norm", v))
            add_vec(p + "indexer.k_norm.weight", L["idx_k_norm"], F32,
                    lambda v, L=L: L.__setitem__("idx_k_norm", v))
        if il == c["ple_layer"]:
            add_mat(p + "ple_key.weight", L["ple_key"], Q8_0,
                    lambda m, L=L: L.__setitem__("ple_key", m))
            add_mat(p + "ple_value.weight", L["ple_value"], Q8_0,
                    lambda m, L=L: L.__setitem__("ple_value", m))
            for nm in ("ple_norm_key", "ple_norm_query", "ple_norm_conv"):
                add(p + nm + ".weight", (hcd,), F32,
                    [v for s in range(hc) for v in L[nm][s]],
                    lambda f, L=L, nm=nm: L.__setitem__(
                        nm, [f[s * H:(s + 1) * H] for s in range(hc)]))
            add(p + "ple_conv1d.weight", (c["ple_conv_k"], hcd), BF16,
                [L["ple_conv_w"][k][ch] for ch in range(hcd)
                 for k in range(c["ple_conv_k"])],
                lambda f, L=L: L.__setitem__("ple_conv_w",
                    [[f[ch * c["ple_conv_k"] + k] for ch in range(hcd)]
                     for k in range(c["ple_conv_k"])]))
        # MoE + shared expert (experts Q8_0: deviation 1)
        add_mat(p + "ffn_gate_inp.weight", L["router"], F32,
                lambda m, L=L: L.__setitem__("router", m))
        E, inter = c["n_expert"], c["ffn_inter"]
        for part, dims in (("gate", (H, inter, E)), ("up", (H, inter, E)),
                           ("down", (inter, H, E))):
            rows, cols = dims[1], dims[0]
            add(p + f"ffn_{part}_exps.weight", dims, Q8_0,
                [v for e in range(E) for v in _flat_mat(L["experts"][e][part])],
                lambda f, L=L, part=part, rows=rows, cols=cols:
                    [L["experts"][e].__setitem__(
                        part, _mat(f[e * rows * cols:(e + 1) * rows * cols],
                                   rows, cols)) for e in range(E)])
        add(p + "ffn_gate_inp_shexp.weight", (H,), F32,
            list(L["shexp_gate"][0]),
            lambda f, L=L: L.__setitem__("shexp_gate", [f]))
        for part in ("gate", "up", "down"):
            add_mat(p + f"ffn_{part}_shexp.weight", L["shexp"][part], Q8_0,
                    lambda m, L=L, part=part: L["shexp"].__setitem__(part, m))
    return tensors


def metadata(model):
    c = model.c
    P = "qwen4exp."
    md = [
        ("general.architecture", "qwen4exp"),
        ("general.name", "qwen4-synth-s727"),
        ("general.alignment", ALIGN),
        (P + "context_length", 256),
        (P + "embedding_length", c["hidden"]),
        (P + "block_count", c["n_layer"]),
        # no feed_forward_length: real MoE form (s681)
        (P + "attention.head_count", c["n_head"]),
        (P + "attention.head_count_kv", c["n_head_kv"]),
        (P + "attention.key_length", c["head_dim"]),
        (P + "attention.value_length", c["head_dim"]),
        (P + "attention.layer_norm_rms_epsilon", 1e-6),
        (P + "rope.freq_base", c["rope_base"]),
        (P + "rope.dimension_count", c["rope_dim"]),
        (P + "rope.dimension_sections", list(c["rope_sections"])),
        (P + "full_attention_interval", c["full_interval"]),
        (P + "ssm.conv_kernel", c["conv_k"]),
        (P + "ssm.inner_size", c["ssm_d"] * c["ssm_nv"]),
        (P + "ssm.state_size", c["ssm_d"]),
        (P + "ssm.time_step_rank", c["ssm_nv"]),
        (P + "ssm.group_count", c["ssm_nk"]),
        (P + "hyper_connection.count", c["hc"]),
        (P + "hyper_connection.low_rank", c["hc_low_rank"]),
        (P + "attention.indexer.head_count", c["indexer_heads"]),
        (P + "attention.indexer.key_length", c["indexer_dim"]),
        (P + "attention.indexer.top_k", c["indexer_top_k"]),
        (P + "attention.compress_ratios",
         [0 if (i + 1) % c["full_interval"] else c["compress_ratio"]
          for i in range(c["n_layer"])]),
        (P + "expert_count", c["n_expert"]),
        (P + "expert_used_count", c["n_expert_used"]),
        (P + "expert_feed_forward_length", c["ffn_inter"]),
        (P + "expert_shared_feed_forward_length", c["shexp_inter"]),
        (P + "ple.layers", [c["ple_layer"]]),
        (P + "ple.ngram_size", c["ple_ngram"]),
        (P + "ple.heads_per_ngram", c["ple_heads_per"]),
        (P + "ple.conv_kernel", c["ple_conv_k"]),
        (P + "ple.eos_token_id", c["ple_eos"]),
        (P + "embedding_length_per_layer_input", c["ple_head_dim"]),
        (P + "ple.layer_multipliers", ("u64", model.ple_multipliers)),
        (P + "ple.head_offsets", ("u64", model.ple_offsets)),
        (P + "ple.head_vocab_sizes", ("u64", model.ple_vocab_sizes)),
        ("tokenizer.ggml.model", "gpt2"),
        ("tokenizer.ggml.pre", "qwen4"),
        # Distinct CJK chars for ids >= 3 so llama.cpp can tokenize a
        # prompt into exact ids for the cross-check (weights unaffected).
        ("tokenizer.ggml.tokens",
         ["<unk>", "<|endoftext|>", "<|im_end|>"]
         + [chr(0x4E00 + i) for i in range(3, c["vocab"])]),
        ("tokenizer.ggml.ignore_merges", True),
        ("tokenizer.ggml.merges", []),
        ("tokenizer.ggml.bos_token_id", 1),
        ("tokenizer.ggml.eos_token_id", c["ple_eos"]),
    ]
    return md


def _enc_str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _enc_value(v):
    if isinstance(v, tuple) and v[0] == "u64":
        return (struct.pack("<IIQ", 9, 10, len(v[1]))
                + b"".join(struct.pack("<Q", x) for x in v[1]))
    if type(v) is bool:
        return struct.pack("<IB", 7, 1 if v else 0)
    if type(v) is int:
        return struct.pack("<II", 4, v)
    if type(v) is float:
        return struct.pack("<If", 6, v)
    if type(v) is str:
        return struct.pack("<I", 8) + _enc_str(v)
    if type(v) is list and (not v or type(v[0]) is str):
        return (struct.pack("<IIQ", 9, 8, len(v))
                + b"".join(_enc_str(x) for x in v))
    if type(v) is list:
        return (struct.pack("<IIQ", 9, 4, len(v))
                + b"".join(struct.pack("<I", x) for x in v))
    raise TypeError(v)


def build_gguf(model, tensors):
    md = metadata(model)
    blobs = [quantize(t["type"], t["flat"]) for t in tensors]
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(md))]
    for k, v in md:
        out += [_enc_str(k), _enc_value(v)]
    offset, infos = 0, []
    for t, blob in zip(tensors, blobs):
        offset = (offset + ALIGN - 1) // ALIGN * ALIGN
        infos.append(_enc_str(t["name"])
                     + struct.pack("<I", len(t["dims"]))
                     + b"".join(struct.pack("<Q", d) for d in t["dims"])
                     + struct.pack("<IQ", t["type"], offset))
        offset += len(blob)
    header = b"".join(out + infos)
    header += b"\x00" * ((ALIGN - len(header) % ALIGN) % ALIGN)
    body = bytearray()
    for blob in blobs:
        body += b"\x00" * ((ALIGN - len(body) % ALIGN) % ALIGN)
        body += blob
    return header + bytes(body)


def dequantized_model():
    """(s115 module, model with dequantized weights, gguf bytes, tensors).
    The model's weights are replaced in place by dequantized values."""
    mod = load_s115()
    model = mod.Model()
    # Deviation 7 (README): s115 PLE head ranges overlap (offsets 97
    # apart, sizes 89..128); the real file/validator require
    # non-overlapping ranges. Keep sizes+multipliers, make offsets
    # cumulative, append the extra table rows (Random(117), gauss
    # 0.3 like the s115 table). Reference uses the same offsets.
    offsets, acc = [], 0
    for size in model.ple_vocab_sizes:
        offsets.append(acc)
        acc += size
    model.ple_offsets = offsets
    rng = random.Random(model.c["seed"] + 2)
    while len(model.ple_table) < acc:
        model.ple_table.append(
            [rng.gauss(0.0, 0.3) for _ in range(model.c["ple_head_dim"])])
    tensors = build_tensors(model)
    data = build_gguf(model, tensors)
    for t in tensors:
        blob = quantize(t["type"], t["flat"])
        t["assign"](dequantize(t["type"], blob, len(t["flat"])))
    return mod, model, data, tensors


def step(model, token, state):
    """s115 Model.step adapted: logits from untied output_w."""
    c = model.c
    emb = model.tok_embd[token]
    res = [list(emb) for _ in range(c["hc"])]
    for il, L in enumerate(model.layers):
        if il == c["ple_layer"]:
            res = model.ple_apply(res, token, state, L)
        mixed, inject = model.hc_mix(res, L["hc_attn"])
        if (il + 1) % c["full_interval"] != 0:
            cur = model.linear_layer(mixed, L, state["layers"][il])
        else:
            cur = model.full_layer(mixed, L, state["layers"][il],
                                   state["pos"])
        res = model.hc_combine(res, cur, inject)
        mixed, inject = model.hc_mix(res, L["hc_ffn"])
        cur = model.moe_layer(mixed, L)
        res = model.hc_combine(res, cur, inject)
    mixed, _ = model.hc_mix(res, model.hc_head)
    logits = [sum(w * x for w, x in zip(row, mixed))
              for row in model.output_w]
    state["prev_tokens"].append(token)
    state["pos"] += 1
    return logits


def reference_run(model, prompt, gen_count):
    """engine-synth semantics: step per prompt token, then greedy;
    records every position's logits (prompt + generated inputs)."""
    state = model.new_state()
    steps, generated, feed = [], [], list(prompt)
    checksum = 0.0
    while len(generated) < gen_count:
        tok = feed.pop(0) if feed else generated[-1]
        pos = state["pos"]
        logits = step(model, tok, state)
        order = sorted(range(len(logits)), key=lambda i: (-logits[i], i))
        steps.append(dict(pos=pos, in_tok=tok, argmax=order[0],
                          top1=logits[order[0]], top2=logits[order[1]],
                          logits=logits))
        checksum += (pos + 1) * sum((i + 1) * v
                                     for i, v in enumerate(logits))
        if not feed:
            generated.append(order[0])
    return dict(prompt=prompt, gen_count=gen_count, generated=generated,
                checksum=checksum, steps=steps)


def make_reference(data, model):
    runs = [reference_run(model, p, g) for p, g in PROMPTS]
    return dict(
        label="s727 synthetic qwen4exp gate reference (f64, dequantized "
              "weights); not real-model support, no speed claim",
        fixture_sha256=hashlib.sha256(data).hexdigest(),
        fixture_bytes=len(data),
        tolerance=dict(argmax="exact every step",
                       max_abs_dlogit=TOL_MAX_DLOGIT),
        runs=runs)


def main(argv):
    out_gguf = argv[1] if len(argv) > 1 else os.path.join(HERE,
                                                          "fixture.gguf")
    _, model, data, tensors = dequantized_model()
    with open(out_gguf, "wb") as f:
        f.write(data)
    ref = make_reference(data, model)
    ref_path = os.path.join(HERE, "reference.json")
    with open(ref_path, "w") as f:
        json.dump(ref, f, indent=1, sort_keys=True)
        f.write("\n")
    types = {}
    for t in tensors:
        types[TYPE_NAME[t["type"]]] = types.get(TYPE_NAME[t["type"]], 0) + 1
    print(f"fixture {out_gguf} {len(data)} bytes sha256="
          f"{ref['fixture_sha256'][:16]} tensors={len(tensors)} {types}")
    for r in ref["runs"]:
        print(f"prompt {r['prompt']} gen={r['generated']} "
              f"checksum={r['checksum']:.6f}")
    print(f"reference {ref_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
