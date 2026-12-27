#!/usr/bin/env python3
"""s236 GGUF metadata-validation probes for engine-v17.

Builds tiny synthetic Qwen3 GGUFs (1 layer, H=256, zero weights,
262-token byte vocab) and runs the engine end-to-end per case, so
metadata/tensor-directory validation is exercised without the
400 MB model. Categories:

  control  valid file, must accept
  reject   invalid file, must clean-reject (exit > 0, no signal)
  gap      currently ACCEPTED but should reject (see
           docs/GGUF-METADATA-AUDIT.md); characterization test --
           when the loader is fixed, flip these to `reject`
  decide   currently accepted; strict-vs-compatible is a policy
           call, pinned here so the choice is explicit

This characterizes the shipped engine copy of the loader, which
has drifted from loader/gguf/gguf_ref.py and
loader/gguf-rattle/gguf_parse.rt (both reject duplicates/overlap
and strict-type optional keys; the engine does not).

Usage: python3 fuzz-gguf/metadata_probes.py [--engine PATH] [-v]
Engine defaults to $ENGINE or ~/workspace/llm.rattle-build/engine_v17.
Exit 0 iff every case matches its pinned verdict; 2 if no engine.
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tokenizer", "encode"))
from reference import BYTE2UNI  # noqa: E402

U32, F32, BOOL, STR, ARR = 4, 6, 7, 8, 9
F64 = 12


def s(x):
    raw = x.encode() if isinstance(x, str) else x
    return struct.pack("<Q", len(raw)) + raw


def kv_entry(key, value):
    """value is (type_id, python_value) or raw bytes for the whole KV."""
    if isinstance(value, bytes):
        return value
    type_id, v = value
    if type_id == U32:
        raw = struct.pack("<I", v)
    elif type_id == F32:
        raw = struct.pack("<f", v)
    elif type_id == F64:
        raw = struct.pack("<d", v)
    elif type_id == BOOL:
        raw = struct.pack("<B", v)
    elif type_id == STR:
        raw = s(v)
    elif type_id == ARR:
        elem, vals = v
        body = (b"".join(s(x) for x in vals) if elem == STR
                else b"".join(struct.pack("<I", x) for x in vals))
        raw = struct.pack("<IQ", elem, len(vals)) + body
    else:
        raise ValueError(type_id)
    return s(key) + struct.pack("<I", type_id) + raw


def default_symbols():
    return ([BYTE2UNI[i] for i in range(256)]
            + ["ab", "<|im_start|>", "<|im_end|>", "<think>",
               "</think>", "<|endoftext|>"])


def build(config=None, meta_replace=None, meta_remove=(), meta_append=(),
          tensor_replace=None, tensor_remove=(), tensor_append=(),
          offset_overrides=None, offset_gap=0, reverse_tensors=False,
          version=3, trailing=0, symbols=None, kinds=None, merges=None):
    cfg = dict(context=16, h=256, layers=1, ffn=256, nq=2, nkv=1,
               d=128, vocab=512)
    cfg.update(config or {})
    symbols = default_symbols() if symbols is None else symbols
    kinds = ([1] * 257 + [3, 3, 4, 4, 3]) if kinds is None else kinds
    merges = ["a b"] if merges is None else merges
    meta = [
        ("general.architecture", (STR, "qwen3")),
        ("general.alignment", (U32, 32)),
        ("qwen3.context_length", (U32, cfg["context"])),
        ("qwen3.embedding_length", (U32, cfg["h"])),
        ("qwen3.block_count", (U32, cfg["layers"])),
        ("qwen3.feed_forward_length", (U32, cfg["ffn"])),
        ("qwen3.attention.head_count", (U32, cfg["nq"])),
        ("qwen3.attention.head_count_kv", (U32, cfg["nkv"])),
        ("qwen3.attention.key_length", (U32, cfg["d"])),
        ("qwen3.attention.value_length", (U32, cfg["d"])),
        ("qwen3.rope.dimension_count", (U32, cfg["d"])),
        ("qwen3.attention.layer_norm_rms_epsilon", (F32, 1e-6)),
        ("qwen3.rope.freq_base", (F32, 1000000.0)),
        ("tokenizer.ggml.model", (STR, "gpt2")),
        ("tokenizer.ggml.pre", (STR, "qwen2")),
        ("tokenizer.ggml.tokens", (ARR, (STR, symbols))),
        ("tokenizer.ggml.token_type", (ARR, (U32, kinds))),
        ("tokenizer.ggml.merges", (ARR, (STR, merges))),
        ("tokenizer.ggml.bos_token_id", (U32, 261)),
        ("tokenizer.ggml.eos_token_id", (U32, 258)),
        ("tokenizer.ggml.add_bos_token", (BOOL, 0)),
    ]
    replace = meta_replace or {}
    meta = [(k, replace.get(k, v)) for k, v in meta
            if k not in meta_remove]
    meta += list(meta_append)

    h, ffn, d = cfg["h"], cfg["ffn"], cfg["d"]
    q_out, kv_out = cfg["nq"] * d, cfg["nkv"] * d
    spec = [("token_embd.weight", (h, cfg["vocab"]), 12),
            ("output_norm.weight", (h,), 0)]
    for layer in range(cfg["layers"]):
        p = f"blk.{layer}."
        spec += [
            (p + "attn_norm.weight", (h,), 0),
            (p + "attn_q.weight", (h, q_out), 12),
            (p + "attn_k.weight", (h, kv_out), 12),
            (p + "attn_v.weight", (h, kv_out), 12),
            (p + "attn_q_norm.weight", (d,), 0),
            (p + "attn_k_norm.weight", (d,), 0),
            (p + "attn_output.weight", (q_out, h), 12),
            (p + "ffn_norm.weight", (h,), 0),
            (p + "ffn_gate.weight", (h, ffn), 12),
            (p + "ffn_up.weight", (h, ffn), 12),
            (p + "ffn_down.weight", (ffn, h), 12),
        ]
    treplace = tensor_replace or {}
    spec = [(n, *treplace.get(n, (dims, tid)))
            for n, dims, tid in spec if n not in tensor_remove]
    spec += list(tensor_append)
    if reverse_tensors:
        spec.reverse()

    align = 32
    for k, v in meta:
        if k == "general.alignment" and isinstance(v, tuple) \
                and v[0] == U32 and 1 <= v[1] <= 4096 \
                and v[1] & (v[1] - 1) == 0:
            align = v[1]

    def byte_size(dims, tid):
        elems = 1
        for dim in dims:
            elems *= dim
        return elems * 4 if tid == 0 else elems // 256 * 144

    infos, offset = b"", 0
    for name, dims, tid in spec:
        off = (offset_overrides or {}).get(name, offset)
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", dim) for dim in dims)
                  + struct.pack("<IQ", tid, off))
        offset = (max(offset, off + byte_size(dims, tid))
                  + offset_gap + align - 1) // align * align
    header = (b"GGUF" + struct.pack("<IQQ", version, len(spec), len(meta))
              + b"".join(kv_entry(k, v) for k, v in meta) + infos)
    # Cap allocation: beyond-EOF / overflow cases only need the
    # header; the parser checks extents against the real file_len.
    data_len = min(offset, 2_000_000) + trailing
    return header + b"\0" * ((-len(header)) % align) + bytes(data_len)


EPS = "qwen3.attention.layer_norm_rms_epsilon"
THETA = "qwen3.rope.freq_base"
CASES = []


def C(name, category, **kwargs):
    CASES.append((name, category, kwargs))


# --- controls -------------------------------------------------------
C("base", "control")
C("eps-tiny-denormal", "control", meta_replace={EPS: (F32, 1e-45)})
C("eps-0.999", "control", meta_replace={EPS: (F32, 0.999)})
C("theta-1e29", "control", meta_replace={THETA: (F32, 1e29)})
C("alignment-1", "control",
  meta_replace={"general.alignment": (U32, 1)})
C("alignment-4096", "control",
  meta_replace={"general.alignment": (U32, 4096)})
C("two-layers", "control", config=dict(layers=2))
C("untied-output", "control",
  tensor_append=[("output.weight", (256, 512), 12)])

# --- must reject: already discharged --------------------------------
for label, val in [("zero", 0.0), ("one", 1.0), ("neg", -1e-6),
                   ("nan", float("nan")), ("inf", float("inf"))]:
    C(f"eps-{label}", "reject", meta_replace={EPS: (F32, val)})
C("eps-f64-type", "reject", meta_replace={EPS: (F64, 1e-6)})
C("eps-missing", "reject", meta_remove={EPS})
for label, val in [("zero", 0.0), ("neg", -1.0),
                   ("nan", float("nan")), ("inf", float("inf")),
                   ("1e30", 1e30)]:
    C(f"theta-{label}", "reject", meta_replace={THETA: (F32, val)})
C("arch-qwen2", "reject",
  meta_replace={"general.architecture": (STR, "qwen2")})
C("arch-wrong-type", "reject",
  meta_replace={"general.architecture": (U32, 3)})
C("arch-missing", "reject", meta_remove={"general.architecture"})
C("h-zero", "reject",
  meta_replace={"qwen3.embedding_length": (U32, 0)})
C("h-wrong-type", "reject",
  meta_replace={"qwen3.embedding_length": (STR, "256")})
C("block-count-missing", "reject", meta_remove={"qwen3.block_count"})
C("head-kv-missing", "reject",
  meta_remove={"qwen3.attention.head_count_kv"})
C("gqa-nonmultiple", "reject", config=dict(nq=3, nkv=2))
C("gqa-kv-gt-q", "reject", config=dict(nq=1, nkv=2))
C("key-length-odd", "reject", config=dict(d=127))
C("value-length-mismatch", "reject",
  meta_replace={"qwen3.attention.value_length": (U32, 64)})
C("rope-dim-mismatch", "reject",
  meta_replace={"qwen3.rope.dimension_count": (U32, 64)})
C("tokenizer-model-mismatch", "reject",
  meta_replace={"tokenizer.ggml.model": (STR, "llama")})
C("tokenizer-pre-mismatch", "reject",
  meta_replace={"tokenizer.ggml.pre": (STR, "default")})
C("alignment-zero", "reject",
  meta_replace={"general.alignment": (U32, 0)})
C("alignment-3", "reject",
  meta_replace={"general.alignment": (U32, 3)})
C("alignment-8192", "reject",
  meta_replace={"general.alignment": (U32, 8192)})
C("tensor-missing", "reject",
  tensor_remove={"blk.0.ffn_down.weight"})
C("tensor-extra", "reject",
  tensor_append=[("blk.1.attn_norm.weight", (256,), 0)])
C("tensor-dims-wrong", "reject",
  tensor_replace={"blk.0.attn_q.weight": ((256, 128), 12)})
C("tensor-type-f16-matvec", "reject",
  tensor_replace={"blk.0.attn_q.weight": ((256, 256), 1)})
C("tensor-type-q4-norm", "reject",
  tensor_replace={"output_norm.weight": ((256,), 12)})
C("tensor-offset-unaligned", "reject",
  offset_overrides={"output_norm.weight": 1})
C("tensor-offset-beyond-eof", "reject",
  offset_overrides={"output_norm.weight": 1 << 40})
C("tensor-dims-overflow", "reject",
  tensor_replace={"token_embd.weight": ((1 << 32, 1 << 32), 12)})
C("tokens-gt-vocab", "reject", config=dict(vocab=256))
C("tokens-missing", "reject", meta_remove={"tokenizer.ggml.tokens"})
C("token-type-missing", "reject",
  meta_remove={"tokenizer.ggml.token_type"})
C("merges-missing", "reject", meta_remove={"tokenizer.ggml.merges"})
C("merges-empty", "reject", merges=[])
C("merges-duplicate", "reject", merges=["a b", "a b"])
C("merges-missing-symbol", "reject", merges=["a c"])
C("token-type-short", "reject",
  kinds=[1] * 256 + [3, 3, 4, 4, 3])
C("token-type-bad-value", "reject",
  kinds=[99] + [1] * 256 + [3, 3, 4, 4, 3])
C("duplicate-normal-symbol", "reject",
  symbols=default_symbols() + ["ab"],
  kinds=[1] * 257 + [3, 3, 4, 4, 3, 1])
C("bos-ge-vocab", "reject",
  meta_replace={"tokenizer.ggml.bos_token_id": (U32, 512)})
C("eos-ge-vocab", "reject",
  meta_replace={"tokenizer.ggml.eos_token_id": (U32, 512)})
C("unknown-meta-type", "reject",
  meta_append=[("x.unknown", s("x.unknown") + struct.pack("<I", 99))])
C("nested-array-meta", "reject",
  meta_append=[("x.nested", s("x.nested")
                + struct.pack("<IIQ", ARR, ARR, 0))])
C("tokens-count-huge", "reject",
  meta_replace={"tokenizer.ggml.tokens":
                s("tokenizer.ggml.tokens")
                + struct.pack("<IIQ", ARR, STR, 10_000_001)})
C("duplicate-kv-bad-first", "reject",
  meta_replace={EPS: (F32, 0.0)}, meta_append=[(EPS, (F32, 1e-6))])
C("duplicate-tensor-bad-first", "reject",
  tensor_replace={"output_norm.weight": ((2,), 0)},
  tensor_append=[("output_norm.weight", (256,), 0)])

# --- gaps: accepted today, should reject ----------------------------
C("duplicate-kv-bad-second", "gap",
  meta_append=[(EPS, (F32, 0.0))])
C("duplicate-arch-bad-second", "gap",
  meta_append=[("general.architecture", (STR, "llama"))])
C("duplicate-tensor-bad-second", "gap",
  tensor_append=[("output_norm.weight", (512,), 0)])
C("tensor-offsets-all-zero", "gap",
  offset_overrides={})  # replaced below: every tensor aliases offset 0
C("tensor-offset-alias-embd", "gap",
  offset_overrides={"blk.0.attn_q.weight": 0})
C("value-length-wrong-type", "gap",
  meta_replace={"qwen3.attention.value_length": (STR, "999")})
C("rope-dim-wrong-type", "gap",
  meta_replace={"qwen3.rope.dimension_count": (STR, "999")})
C("tokenizer-model-wrong-type", "gap",
  meta_replace={"tokenizer.ggml.model": (U32, 1)})
C("tokenizer-pre-wrong-type", "gap",
  meta_replace={"tokenizer.ggml.pre": (U32, 1)})
C("bos-wrong-type", "gap",
  meta_replace={"tokenizer.ggml.bos_token_id": (STR, "261")})
C("eos-wrong-type", "gap",
  meta_replace={"tokenizer.ggml.eos_token_id": (STR, "258")})
C("add-bos-wrong-type", "gap",
  meta_replace={"tokenizer.ggml.add_bos_token": (U32, 1)})
C("alignment-wrong-type", "gap",
  meta_replace={"general.alignment": (STR, "32")})
C("bool-byte-2", "gap",
  meta_replace={"tokenizer.ggml.add_bos_token": (BOOL, 2)})
C("invalid-utf8-unknown-key", "gap",
  meta_append=[("raw", s(b"\xff") + struct.pack("<II", U32, 1))])
C("shape-h128-cols-not-256", "gap", config=dict(h=128))
C("shape-ffn160-rows-not-64", "gap", config=dict(ffn=160))
C("shape-d2-ne0-not-block", "gap", config=dict(nq=1, d=2))
C("shape-d6-attn-scalar", "gap", config=dict(nq=1, d=6))

# --- decide: accepted, policy call ----------------------------------
C("optional-keys-missing", "decide",
  meta_remove={"general.alignment", "qwen3.attention.value_length",
               "qwen3.rope.dimension_count", "tokenizer.ggml.model",
               "tokenizer.ggml.pre", "tokenizer.ggml.bos_token_id",
               "tokenizer.ggml.eos_token_id",
               "tokenizer.ggml.add_bos_token"})
C("context-huge", "decide", config=dict(context=0xFFFFFFFF))
C("vocab-rows-gt-tokens", "decide", config=dict(vocab=4096))
C("eos-normal-token", "decide",
  meta_replace={"tokenizer.ggml.eos_token_id": (U32, 0)})
C("padding-huge", "decide",
  meta_append=[("tokenizer.ggml.padding_token_id",
                (U32, 0xFFFFFFFF))])
C("file-type-99", "decide",
  meta_append=[("general.file_type", (U32, 99))])
C("unknown-key", "decide", meta_append=[("x.custom", (U32, 1))])
C("version-2", "decide", version=2)
C("tensor-order-reversed", "decide", reverse_tensors=True)
C("data-gaps", "decide", offset_gap=4096)
C("trailing-bytes", "decide", trailing=4096)
C("duplicate-special-symbol", "decide",
  symbols=default_symbols() + ["<|im_end|>"],
  kinds=[1] * 257 + [3, 3, 4, 4, 3, 3])

C("arch-invalid-utf8", "reject",
  meta_replace={"general.architecture": (STR, b"\xff")})
C("tensor-name-invalid-utf8-extra", "reject",
  tensor_append=[(b"\xff", (256,), 0)])
C("tokens-elem-type-wrong", "reject",
  meta_replace={"tokenizer.ggml.tokens": (ARR, (U32, [1, 2, 3]))})
C("merges-elem-type-wrong", "reject",
  meta_replace={"tokenizer.ggml.merges": (ARR, (U32, [1]))})
C("tensor-ndims-3", "reject",
  tensor_replace={"output_norm.weight": ((256, 1, 1), 0)})
C("duplicate-alignment-bad-second", "gap",
  meta_append=[("general.alignment", (U32, 3))])
C("rope-scaling-ignored", "gap",
  meta_append=[("qwen3.rope.scaling.factor", (F32, 2.0))])
C("sliding-window-ignored", "gap",
  meta_append=[("qwen3.attention.sliding_window", (U32, 128))])
C("add-eos-ignored", "gap",
  meta_append=[("tokenizer.ggml.add_eos_token", (BOOL, 1))])
C("bos-beyond-tokens", "gap",
  meta_replace={"tokenizer.ggml.bos_token_id": (U32, 400)})
C("eos-beyond-tokens", "gap",
  meta_replace={"tokenizer.ggml.eos_token_id": (U32, 400)})
C("general-name-wrong-type", "decide",
  meta_append=[("general.name", (U32, 1))])
C("chat-template-wrong-type", "decide",
  meta_append=[("tokenizer.chat_template", (U32, 1))])


def fix_alias_case():
    # tensor-offsets-all-zero needs every spec name; rebuild kwargs
    # from a base build's spec by naming the 13 base tensors.
    names = ["token_embd.weight", "output_norm.weight"] + [
        "blk.0." + n for n in (
            "attn_norm.weight", "attn_q.weight", "attn_k.weight",
            "attn_v.weight", "attn_q_norm.weight",
            "attn_k_norm.weight", "attn_output.weight",
            "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight",
            "ffn_down.weight")]
    for i, (name, cat, kwargs) in enumerate(CASES):
        if name == "tensor-offsets-all-zero":
            CASES[i] = (name, cat,
                        dict(offset_overrides={n: 0 for n in names}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine",
                    default=os.environ.get(
                        "ENGINE",
                        os.path.expanduser(
                            "~/workspace/llm.rattle-build/engine_v17")))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(args.engine):
        print(f"engine not found: {args.engine} "
              "(build engine-v17 or pass --engine)", file=sys.stderr)
        return 2
    fix_alias_case()
    failures, counts = [], {}
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "probe.gguf")
        for name, category, kwargs in CASES:
            with open(path, "wb") as f:
                f.write(build(**kwargs))
            try:
                p = subprocess.run(
                    [args.engine, path, "--ids", "97", "--gen", "1"],
                    capture_output=True, text=True, timeout=10)
                rc, out = p.returncode, p.stdout + p.stderr
            except subprocess.TimeoutExpired:
                rc, out = None, "timeout"
            accepted = rc == 0
            want = category != "reject"
            counts[category] = counts.get(category, 0) + 1
            ok = accepted == want and rc is not None and rc >= 0
            tail = [ln for ln in out.splitlines() if ln.strip()]
            if args.verbose or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {category:7s} "
                      f"{name:34s} rc={rc} "
                      f"{tail[-1][:100] if tail else ''}")
            if not ok:
                failures.append(name)
    print("cases:", ", ".join(f"{k}={v}" for k, v in
                              sorted(counts.items())),
          f"total={len(CASES)} failures={len(failures)}")
    if failures:
        print("FAIL:", ", ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
