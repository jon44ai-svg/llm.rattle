#!/usr/bin/env python3
"""Build a synthetic Qwen3-shaped GGUF in /tmp and test gguf_ref.py.

Run: python3 test_gguf_ref.py   (exit 0 = all pass)
The synthetic file mimics a Qwen3-0.6B-class Q4_K_M header at toy
scale: same metadata keys/types, same tensor naming, Q4_K/Q6_K/F32
mix, alignment 32, tied embeddings (no output.weight).
"""
import hashlib
import struct
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gguf_ref import GgufError, parse, tensor_byte_size  # noqa: E402

OUT = "/tmp/synthetic-qwen3-q4km.gguf"

# metadata type ids
U32, F32, BOOL, STR, ARR, U64 = 4, 6, 7, 8, 9, 10
F32_T, Q4_K, Q6_K = 0, 12, 14


def s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv_str(key, val):
    return s(key) + struct.pack("<I", STR) + s(val)


def kv_u32(key, val):
    return s(key) + struct.pack("<II", U32, val)


def kv_f32(key, val):
    return s(key) + struct.pack("<If", F32, val)


def kv_bool(key, val):
    return s(key) + struct.pack("<IB", BOOL, val)


def kv_arr_str(key, vals):
    return (s(key) + struct.pack("<IIQ", ARR, STR, len(vals))
            + b"".join(s(v) for v in vals))


def kv_arr_u32(key, vals):
    return (s(key) + struct.pack("<IIQ", ARR, U32, len(vals))
            + b"".join(struct.pack("<I", v) for v in vals))


def build(alignment=32, corrupt=None):
    meta = b"".join([
        kv_str("general.architecture", "qwen3"),
        kv_str("general.name", "Synthetic Qwen3 toy"),
        kv_u32("general.alignment", alignment),
        kv_u32("general.file_type", 15),  # MOSTLY_Q4_K_M in ggml ftype enum
        kv_u32("qwen3.context_length", 40960),
        kv_u32("qwen3.embedding_length", 1024),
        kv_u32("qwen3.block_count", 2),
        kv_u32("qwen3.feed_forward_length", 3072),
        kv_u32("qwen3.attention.head_count", 16),
        kv_u32("qwen3.attention.head_count_kv", 8),
        kv_u32("qwen3.attention.key_length", 128),
        kv_f32("qwen3.attention.layer_norm_rms_epsilon", 1e-6),
        kv_f32("qwen3.rope.freq_base", 1000000.0),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_arr_str("tokenizer.ggml.tokens", ["<unk>", "hello", " world", "▁"]),
        kv_arr_u32("tokenizer.ggml.token_type", [3, 1, 1, 1]),
        kv_u32("tokenizer.ggml.bos_token_id", 151643),
        kv_u32("tokenizer.ggml.eos_token_id", 151645),
        kv_bool("tokenizer.ggml.add_bos_token", False),
    ])
    kv_count = 19

    # (name, dims ne[] innermost-first, type) — toy vocab 512 rows
    spec = [
        ("token_embd.weight", (1024, 512), Q6_K),
        ("blk.0.attn_norm.weight", (1024,), F32_T),
        ("blk.0.attn_q.weight", (1024, 2048), Q4_K),
        ("blk.0.attn_k.weight", (1024, 1024), Q4_K),
        ("blk.0.ffn_down.weight", (3072, 1024), Q6_K),
        ("output_norm.weight", (1024,), F32_T),
    ]
    infos, blobs, offset = b"", [], 0
    for name, dims, tid in spec:
        size = tensor_byte_size(name, dims, tid)
        blob = bytes((i * 31 + len(name)) & 0xFF for i in range(size))
        blobs.append((offset, blob))
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset += size
        offset = (offset + alignment - 1) // alignment * alignment

    header = b"GGUF" + struct.pack("<IQQ", 3, len(spec), kv_count) + meta + infos
    pad = (-len(header)) % alignment
    data = bytearray(b"\x00" * offset)
    for off, blob in blobs:
        data[off:off + len(blob)] = blob
    blob = header + b"\x00" * pad + bytes(data)

    if corrupt == "magic":
        blob = b"NOPE" + blob[4:]
    elif corrupt == "version":
        blob = blob[:4] + struct.pack("<I", 1) + blob[8:]
    elif corrupt == "kv_count":
        blob = blob[:16] + struct.pack("<Q", 1 << 60) + blob[24:]
    elif corrupt == "truncate":
        blob = blob[:-10]
    elif corrupt == "tensor_count":
        blob = blob[:8] + struct.pack("<Q", 1 << 40) + blob[16:]
    return blob


def expect_error(label, blob):
    try:
        parse(blob)
    except GgufError as e:
        print(f"  ok reject {label}: {e}")
        return
    raise AssertionError(f"{label}: parsed but should have been rejected")


def main():
    blob = build()
    with open(OUT, "wb") as f:
        f.write(blob)
    print(f"wrote {OUT}: {len(blob)} bytes sha256={hashlib.sha256(blob).hexdigest()[:16]}")

    g = parse(open(OUT, "rb").read())
    assert g.version == 3 and g.alignment == 32
    assert g.data_start % 32 == 0
    m = g.metadata
    assert m["general.architecture"] == "qwen3"
    assert m["qwen3.block_count"] == 2 and m["qwen3.embedding_length"] == 1024
    assert abs(m["qwen3.attention.layer_norm_rms_epsilon"] - 1e-6) < 1e-12
    assert m["tokenizer.ggml.tokens"][1] == "hello"
    assert m["tokenizer.ggml.token_type"] == [3, 1, 1, 1]
    assert m["tokenizer.ggml.add_bos_token"] is False
    assert len(g.tensors) == 6

    emb = g.by_name("token_embd.weight")
    assert emb.type_name == "Q6_K" and emb.dims == (1024, 512)
    assert emb.byte_size == (1024 // 256) * 210 * 512 == 430080
    q = g.by_name("blk.0.attn_q.weight")
    assert q.type_name == "Q4_K" and q.byte_size == 4 * 144 * 2048
    for t in g.tensors:
        assert t.abs_offset == g.data_start + t.offset
        assert t.abs_offset % 32 == 0
        assert len(g.tensor_bytes(t)) == t.byte_size
    # data round-trip: first byte of attn_q blob is len(name) & 0xFF
    assert g.tensor_bytes(q)[0] == len(q.name) & 0xFF
    total = sum(t.byte_size for t in g.tensors)
    print(f"  ok parse: {len(m)} KV, {len(g.tensors)} tensors, "
          f"data_start={g.data_start}, tensor bytes={total}")

    # alignment override honoured
    g16 = parse(build(alignment=16))
    assert g16.alignment == 16 and g16.data_start % 16 == 0
    print("  ok alignment=16 variant")

    for label in ("magic", "version", "kv_count", "tensor_count", "truncate"):
        expect_error(label, build(corrupt=label))

    # hand-corruptions needing offset surgery
    bad = bytearray(build())
    bad[-1:] = b""  # truncate last tensor by 1
    expect_error("truncate-1", bytes(bad))
    expect_error("empty", b"")
    expect_error("header-only", b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + b"\x00" * 8
                 if False else b"GGUF")  # truncated header
    # zero tensors/KV is legal GGUF
    empty = parse(b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + b"\x00" * 8)
    assert empty.tensors == [] and empty.data_start == 32
    print("  ok zero-tensor file, data_start=32")
    print("ALL TESTS PASS")


if __name__ == "__main__":
    main()
