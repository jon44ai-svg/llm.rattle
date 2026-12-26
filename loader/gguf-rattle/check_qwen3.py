#!/usr/bin/env python3
"""Test typed KV getters + validate_qwen3 in gguf_parse (Rattle).

The parser synthetic (/tmp/synthetic-qwen3-q4km.gguf) is a partial
Qwen3: config extraction must succeed with exact values, validation
must reject it (incomplete layer tensor sets). The pass case is a
complete toy Qwen3 built here: H=256 L=2 I=512 nq=8 nkv=2 D=64
(head_count*key_length=512 != H, the Qwen3 trap), vocab=64, mixed
Q4_K/Q6_K/Q8_0/F32 types, tied embeddings. Mutations then break one
thing at a time: KV type/value traps (getters are strict, no
coercion), tokenizer consistency, missing/extra/transposed tensors,
unsupported types per role, tied vs untied output.

Run: python3 check_qwen3.py   (exit 0 = pass; build first: ./build.sh)
"""
import struct
import subprocess
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../gguf")
from gguf_ref import tensor_byte_size  # noqa: E402
import test_gguf_ref  # noqa: E402

HERE = __file__.rsplit("/", 1)[0]
BIN = HERE + "/gguf_parse"
CASE = "/tmp/gguf-qwen3-case.gguf"

# metadata type ids
U32, I32, F32, BOOL, STR, ARR, U64, F64 = 4, 5, 6, 7, 8, 9, 10, 12
# ggml type ids
F32_T, F16_T, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K = 0, 1, 2, 8, 12, 13, 14

H, L, FFN, NQ, NKV, D, VOCAB = 256, 2, 512, 8, 2, 64, 64


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv_str(v):
    return struct.pack("<I", STR) + s(v)


def kv_u32(v):
    return struct.pack("<II", U32, v)


def kv_i32(v):
    return struct.pack("<Ii", I32, v)


def kv_u64(v):
    return struct.pack("<IQ", U64, v)


def kv_f32(v):
    return struct.pack("<If", F32, v)


def kv_f64(v):
    return struct.pack("<Id", F64, v)


def kv_bool(v):
    return struct.pack("<IB", BOOL, v)


def kv_arr_str(vals):
    return (struct.pack("<IIQ", ARR, STR, len(vals))
            + b"".join(s(v) for v in vals))


def kv_arr_u32(vals):
    return (struct.pack("<IIQ", ARR, U32, len(vals))
            + b"".join(struct.pack("<I", v) for v in vals))


def kv_arr_i32(vals):
    return (struct.pack("<IIQ", ARR, I32, len(vals))
            + b"".join(struct.pack("<i", v) for v in vals))


def tokens(n=VOCAB):
    return ["<unk>", "<bos>", "<eos>"] + [f"t{i}" for i in range(3, n)]


def default_meta():
    return [
        ["general.architecture", kv_str("qwen3")],
        ["general.alignment", kv_u32(32)],
        ["general.file_type", kv_u32(15)],
        ["qwen3.context_length", kv_u32(4096)],
        ["qwen3.embedding_length", kv_u32(H)],
        ["qwen3.block_count", kv_u32(L)],
        ["qwen3.feed_forward_length", kv_u32(FFN)],
        ["qwen3.attention.head_count", kv_u32(NQ)],
        ["qwen3.attention.head_count_kv", kv_u32(NKV)],
        ["qwen3.attention.key_length", kv_u32(D)],
        ["qwen3.attention.layer_norm_rms_epsilon", kv_f32(1e-6)],
        ["qwen3.rope.freq_base", kv_f32(1000000.0)],
        ["tokenizer.ggml.model", kv_str("gpt2")],
        ["tokenizer.ggml.pre", kv_str("qwen2")],
        ["tokenizer.ggml.tokens", kv_arr_str(tokens())],
        ["tokenizer.ggml.token_type", kv_arr_i32([3, 3, 3] + [1] * (VOCAB - 3))],
        ["tokenizer.ggml.merges", kv_arr_str(["a b", "c d"])],
        ["tokenizer.ggml.bos_token_id", kv_u32(1)],
        ["tokenizer.ggml.eos_token_id", kv_u32(2)],
        ["tokenizer.ggml.add_bos_token", kv_bool(False)],
    ]


def default_tensors():
    spec = [("token_embd.weight", (H, VOCAB), Q6_K)]
    for i in range(L):
        p = f"blk.{i}."
        spec += [
            (p + "attn_norm.weight", (H,), F32_T),
            (p + "attn_q.weight", (H, NQ * D), Q4_K),
            (p + "attn_k.weight", (H, NKV * D), Q4_K),
            (p + "attn_v.weight", (H, NKV * D), Q6_K),
            (p + "attn_q_norm.weight", (D,), F32_T),
            (p + "attn_k_norm.weight", (D,), F32_T),
            (p + "attn_output.weight", (NQ * D, H), Q4_K),
            (p + "ffn_norm.weight", (H,), F32_T),
            (p + "ffn_gate.weight", (H, FFN), Q4_K),
            (p + "ffn_up.weight", (H, FFN), Q8_0),
            (p + "ffn_down.weight", (FFN, H), Q6_K),
        ]
    spec.append(("output_norm.weight", (H,), F32_T))
    return spec


def build(meta, spec, alignment=32):
    meta_b = b"".join(s(k) + v for k, v in meta)
    infos, blobs, offset = b"", [], 0
    for name, dims, tid in spec:
        size = tensor_byte_size(name, dims, tid)
        blobs.append((offset, bytes([len(name) & 0xFF]) * size))
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset += size
        offset = (offset + alignment - 1) // alignment * alignment
    header = (b"GGUF" + struct.pack("<IQQ", 3, len(spec), len(meta))
              + meta_b + infos)
    pad = (-len(header)) % alignment
    data = bytearray(b"\x00" * offset)
    for off, blob in blobs:
        data[off:off + len(blob)] = blob
    return header + b"\x00" * pad + bytes(data)


def set_meta(meta, key, encoded):
    meta = [m for m in meta if m[0] != key]
    if encoded is not None:
        meta.append([key, encoded])
    return meta


def set_tensor(spec, name, dims=None, tid=None):
    return [(n, dims if n == name and dims else d,
             tid if n == name and tid is not None else t)
            for n, d, t in spec]


def drop_tensor(spec, name):
    return [t for t in spec if t[0] != name]


def run(data, mode):
    with open(CASE, "wb") as f:
        f.write(data)
    r = subprocess.run([BIN, CASE, mode], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def f32bits(v):
    return f"{struct.unpack('<I', struct.pack('<f', v))[0]:08x}"


TOY_CONFIG = (
    f"qwen3 context_length=4096 embedding_length={H} block_count={L} "
    f"feed_forward_length={FFN} head_count={NQ} head_count_kv={NKV} "
    f"key_length={D} rms_eps_bits={f32bits(1e-6)} "
    f"rope_freq_base_bits={f32bits(1000000.0)} "
    f"bos=1 eos=2 add_bos=false tokens={VOCAB}\n"
)


def pass_case(label, meta, spec, valid_line):
    code, out, err = run(build(meta, spec), "--qwen3")
    assert code == 0, f"{label}: exit {code}: {err}"
    assert out == TOY_CONFIG + valid_line, f"{label}: stdout {out!r}"
    print(f"  ok pass {label}")


def reject_case(label, meta, spec, mode, needle):
    code, out, err = run(build(meta, spec), mode)
    assert code == 1, f"{label}: exit {code} stdout={out!r}"
    assert err.startswith("error: qwen3: ") and needle in err, \
        f"{label}: stderr {err!r}, want {needle!r}"
    print(f"  ok reject {label}: {err.strip()}")


def main():
    meta, spec = default_meta(), default_tensors()

    # Parser synthetic: extraction exact, validation rejects (partial).
    synth = test_gguf_ref.build()
    code, out, err = run(synth, "--qwen3-config")
    assert code == 0, f"synthetic config: exit {code}: {err}"
    assert out == (
        "qwen3 context_length=40960 embedding_length=1024 block_count=2 "
        "feed_forward_length=3072 head_count=16 head_count_kv=8 "
        f"key_length=128 rms_eps_bits={f32bits(1e-6)} "
        f"rope_freq_base_bits={f32bits(1000000.0)} "
        "bos=151643 eos=151645 add_bos=false tokens=4\n"), out
    print("  ok synthetic --qwen3-config exact")
    code, out, err = run(synth, "--qwen3")
    assert code == 1 and "missing tensor blk.0.attn_v.weight" in err, (code, err)
    print(f"  ok synthetic --qwen3 rejects partial file: {err.strip()}")

    # Complete toy: tied, untied, token_type UINT32, weights-only,
    # padded vocab (tokens < embedding rows).
    pass_case("toy tied", meta, spec,
              f"qwen3 valid vocab={VOCAB} tied_embeddings=true tensors=24\n")
    pass_case("toy untied output.weight", meta,
              spec + [("output.weight", (H, VOCAB), Q4_K)],
              f"qwen3 valid vocab={VOCAB} tied_embeddings=false tensors=25\n")
    pass_case("token_type UINT32",
              set_meta(meta, "tokenizer.ggml.token_type",
                       kv_arr_u32([1] * VOCAB)), spec,
              f"qwen3 valid vocab={VOCAB} tied_embeddings=true tensors=24\n")
    weights_only = meta
    for k in ("tokenizer.ggml.model", "tokenizer.ggml.pre",
              "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
              "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id",
              "tokenizer.ggml.eos_token_id", "tokenizer.ggml.add_bos_token"):
        weights_only = set_meta(weights_only, k, None)
    code, out, err = run(build(weights_only, spec), "--qwen3")
    assert code == 0 and "bos=none eos=none add_bos=none tokens=none" in out, \
        (code, out, err)
    print("  ok pass weights-only (no tokenizer block)")
    padded = set_meta(meta, "tokenizer.ggml.tokens", kv_arr_str(tokens(32)))
    padded = set_meta(padded, "tokenizer.ggml.token_type",
                      kv_arr_i32([1] * 32))
    code, out, err = run(build(padded, spec), "--qwen3")
    assert code == 0 and "tokens=32" in out, (code, out, err)
    print("  ok pass padded vocab (tokens=32 < vocab=64)")

    # KV getter / config traps (--qwen3-config).
    cfg_traps = [
        ("arch llama", "general.architecture", kv_str("llama"),
         'general.architecture is "llama"'),
        ("arch missing", "general.architecture", None,
         "missing metadata key general.architecture"),
        ("arch UINT32", "general.architecture", kv_u32(3),
         "general.architecture is UINT32, expected STRING"),
        ("context missing", "qwen3.context_length", None,
         "missing metadata key qwen3.context_length"),
        ("context UINT64 no coercion", "qwen3.context_length", kv_u64(4096),
         "qwen3.context_length is UINT64, expected UINT32"),
        ("context INT32 no coercion", "qwen3.context_length", kv_i32(4096),
         "qwen3.context_length is INT32, expected UINT32"),
        ("context zero", "qwen3.context_length", kv_u32(0),
         "qwen3.context_length must be > 0"),
        ("block_count zero", "qwen3.block_count", kv_u32(0),
         "qwen3.block_count must be > 0"),
        ("embedding zero", "qwen3.embedding_length", kv_u32(0),
         "qwen3.embedding_length must be > 0"),
        ("nq not multiple of nkv", "qwen3.attention.head_count", kv_u32(7),
         "head_count 7 is not a multiple of head_count_kv 2"),
        ("nkv > nq", "qwen3.attention.head_count_kv", kv_u32(16),
         "head_count 8 is not a multiple of head_count_kv 16"),
        ("key_length odd", "qwen3.attention.key_length", kv_u32(63),
         "key_length 63 is odd"),
        ("eps FLOAT64 no coercion",
         "qwen3.attention.layer_norm_rms_epsilon", kv_f64(1e-6),
         "layer_norm_rms_epsilon is FLOAT64, expected FLOAT32"),
        ("eps zero", "qwen3.attention.layer_norm_rms_epsilon", kv_f32(0.0),
         "layer_norm_rms_epsilon"),
        ("eps negative", "qwen3.attention.layer_norm_rms_epsilon",
         kv_f32(-1e-6), "layer_norm_rms_epsilon"),
        ("eps NaN", "qwen3.attention.layer_norm_rms_epsilon",
         kv_f32(float("nan")), "layer_norm_rms_epsilon"),
        ("eps 1.0", "qwen3.attention.layer_norm_rms_epsilon", kv_f32(1.0),
         "layer_norm_rms_epsilon"),
        ("rope zero", "qwen3.rope.freq_base", kv_f32(0.0), "rope.freq_base"),
        ("rope inf", "qwen3.rope.freq_base", kv_f32(float("inf")),
         "rope.freq_base"),
        ("rope missing", "qwen3.rope.freq_base", None,
         "missing metadata key qwen3.rope.freq_base"),
        ("file_type STRING", "general.file_type", kv_str("q4"),
         "general.file_type is STRING, expected UINT32"),
        ("tokenizer model llama", "tokenizer.ggml.model", kv_str("llama"),
         'tokenizer.ggml.model is "llama"'),
        ("tokenizer pre llama-bpe", "tokenizer.ggml.pre",
         kv_str("llama-bpe"), 'tokenizer.ggml.pre is "llama-bpe"'),
        ("tokens ARRAY UINT32", "tokenizer.ggml.tokens",
         kv_arr_u32([1] * VOCAB), "tokens is ARRAY of UINT32"),
        ("tokens empty", "tokenizer.ggml.tokens", kv_arr_str([]),
         "tokens is empty"),
        ("tokens STRING not ARRAY", "tokenizer.ggml.tokens", kv_str("x"),
         "tokens is STRING, expected ARRAY"),
        ("token_type length mismatch", "tokenizer.ggml.token_type",
         kv_arr_i32([1] * (VOCAB - 1)), "token_type length 63 != tokens"),
        ("token_type ARRAY STRING", "tokenizer.ggml.token_type",
         kv_arr_str(["x"] * VOCAB), "token_type is ARRAY of STRING"),
        ("merges ARRAY UINT32", "tokenizer.ggml.merges", kv_arr_u32([1]),
         "merges is ARRAY of UINT32"),
        ("merges empty", "tokenizer.ggml.merges", kv_arr_str([]),
         "merges is empty"),
        ("bos STRING", "tokenizer.ggml.bos_token_id", kv_str("1"),
         "bos_token_id is STRING, expected UINT32"),
        ("add_bos UINT32", "tokenizer.ggml.add_bos_token", kv_u32(0),
         "add_bos_token is UINT32, expected BOOL"),
    ]
    for label, key, enc, needle in cfg_traps:
        reject_case(label, set_meta(meta, key, enc), spec,
                    "--qwen3-config", needle)
    no_tokens = set_meta(meta, "tokenizer.ggml.tokens", None)
    reject_case("token_type without tokens", no_tokens, spec,
                "--qwen3-config", "token_type present without")

    # Tensor-set / dims / type traps (--qwen3).
    tensor_traps = [
        ("missing blk.1 attn_v", meta, drop_tensor(spec, "blk.1.attn_v.weight"),
         "missing tensor blk.1.attn_v.weight"),
        ("missing output_norm", meta, drop_tensor(spec, "output_norm.weight"),
         "missing tensor output_norm.weight"),
        ("missing token_embd", meta, drop_tensor(spec, "token_embd.weight"),
         "missing tensor token_embd.weight"),
        ("block_count 3, 2 layers",
         set_meta(meta, "qwen3.block_count", kv_u32(3)), spec,
         "missing tensor blk.2.attn_norm.weight"),
        ("block_count huge fails fast",
         set_meta(meta, "qwen3.block_count", kv_u32(1 << 30)), spec,
         "missing tensor blk.2.attn_norm.weight"),
        ("block_count 1, blk.1 present",
         set_meta(meta, "qwen3.block_count", kv_u32(1)), spec,
         "unexpected tensor blk.1.attn_norm.weight"),
        ("extra bias tensor", meta,
         spec + [("blk.0.attn_q.bias", (NQ * D,), F32_T)],
         "unexpected tensor blk.0.attn_q.bias"),
        ("extra rope_freqs", meta, spec + [("rope_freqs.weight", (D,), F32_T)],
         "unexpected tensor rope_freqs.weight"),
        ("attn_q transposed", meta,
         set_tensor(spec, "blk.0.attn_q.weight", dims=(NQ * D, H)),
         "tensor blk.0.attn_q.weight has"),
        ("attn_k kv dims wrong", meta,
         set_tensor(spec, "blk.0.attn_k.weight", dims=(H, H)),
         "tensor blk.0.attn_k.weight has"),
        ("ffn_down swapped", meta,
         set_tensor(spec, "blk.0.ffn_down.weight", dims=(H, FFN)),
         "tensor blk.0.ffn_down.weight has"),
        ("attn_q_norm H not D", meta,
         set_tensor(spec, "blk.0.attn_q_norm.weight", dims=(H,)),
         "tensor blk.0.attn_q_norm.weight has"),
        ("token_embd H mismatch", meta,
         set_tensor(spec, "token_embd.weight", dims=(512, VOCAB)),
         "tensor token_embd.weight has"),
        ("output_norm dims wrong", meta,
         set_tensor(spec, "output_norm.weight", dims=(512,)),
         "tensor output_norm.weight has"),
        ("untied output dims wrong", meta,
         spec + [("output.weight", (H, 32), Q4_K)],
         "tensor output.weight has"),
        ("attn_norm F16 not F32", meta,
         set_tensor(spec, "blk.0.attn_norm.weight", tid=F16_T),
         "expected F32 norm"),
        ("attn_q_norm Q8_0 not F32", meta,
         set_tensor(spec, "blk.0.attn_q_norm.weight", tid=Q8_0),
         "expected F32 norm"),
        ("attn_q Q5_K unsupported", meta,
         set_tensor(spec, "blk.0.attn_q.weight", tid=Q5_K),
         "unsupported matvec type"),
        ("token_embd Q4_0 unsupported", meta,
         set_tensor(spec, "token_embd.weight", tid=Q4_0),
         "unsupported matvec type"),
        ("tokens exceed vocab",
         set_meta(set_meta(meta, "tokenizer.ggml.tokens",
                           kv_arr_str(tokens(VOCAB + 1))),
                  "tokenizer.ggml.token_type", kv_arr_i32([1] * (VOCAB + 1))),
         spec, "tokens length 65 exceeds vocab 64"),
        ("bos >= vocab",
         set_meta(meta, "tokenizer.ggml.bos_token_id", kv_u32(VOCAB)), spec,
         "bos_token_id 64 >= vocab 64"),
        ("eos >= vocab",
         set_meta(meta, "tokenizer.ggml.eos_token_id", kv_u32(100)), spec,
         "eos_token_id 100 >= vocab 64"),
        ("bos beyond tokens array",
         set_meta(set_meta(set_meta(meta, "tokenizer.ggml.tokens",
                                    kv_arr_str(tokens(32))),
                           "tokenizer.ggml.token_type", kv_arr_i32([1] * 32)),
                  "tokenizer.ggml.bos_token_id", kv_u32(63)),
         spec, "index 63 out of range"),
        ("bos token empty",
         set_meta(meta, "tokenizer.ggml.tokens",
                  kv_arr_str(["<unk>", "", "<eos>"]
                             + [f"t{i}" for i in range(3, VOCAB)])),
         spec, "(bos) is empty"),
        ("eos token empty",
         set_meta(meta, "tokenizer.ggml.tokens",
                  kv_arr_str(["<unk>", "<bos>", ""]
                             + [f"t{i}" for i in range(3, VOCAB)])),
         spec, "(eos) is empty"),
    ]
    for label, m, sp, needle in tensor_traps:
        reject_case(label, m, sp, "--qwen3", needle)

    print("ALL QWEN3 CHECKS PASS")


if __name__ == "__main__":
    main()
