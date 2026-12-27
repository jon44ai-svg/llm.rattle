#!/usr/bin/env python3
"""Generate a small synthetic GGUF + expected.txt for the arena probe.

Deterministic, no model download. Tensors: Q6_K token_embd, F32 norm,
Q4_K attn_q (16 blocks, block 0 has hand-set d/dmin/scales), Q4_K attn_k.
expected.txt is computed here independently of the Rattle probe
(FNV-1a64 checksums, offsets, Q4_K/Q6_K block fields, f16->f32 bits).
"""
import struct
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gguf-arena-synthetic.gguf"
EXP = sys.argv[2] if len(sys.argv) > 2 else "/tmp/gguf-arena-expected.txt"
ALIGN = 32
F32_T, Q4_K, Q6_K = 0, 12, 14
BLOCK = {F32_T: (1, 4), Q4_K: (256, 144), Q6_K: (256, 210)}


def s(t):
    raw = t.encode()
    return struct.pack("<Q", len(raw)) + raw


def fnv(data):
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def blob(name, size):
    return bytes((i * 31 + len(name) * 7) & 0xFF for i in range(size))


def q4k_attn_q(size):
    data = bytearray(blob("blk.0.attn_q.weight", size))
    # Block 0: d=0.25 (f16), dmin=0.5 (f16), scales 0..11, qs pattern.
    struct.pack_into("<e", data, 0, 0.25)
    struct.pack_into("<e", data, 2, 0.5)
    data[4:16] = bytes(range(12))
    data[16:144] = bytes((i * 3 + 1) & 0xFF for i in range(128))
    # Block 5: d=-1.5, dmin=2.0.
    struct.pack_into("<e", data, 5 * 144, -1.5)
    struct.pack_into("<e", data, 5 * 144 + 2, 2.0)
    return bytes(data)


def build():
    meta = b"".join([
        s("general.architecture") + struct.pack("<I", 8) + s("qwen3"),
        s("general.alignment") + struct.pack("<II", 4, ALIGN),
        s("qwen3.block_count") + struct.pack("<II", 4, 1),
        s("qwen3.embedding_length") + struct.pack("<II", 4, 512),
        s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3)
        + s("<unk>") + s("hello") + s("world"),
    ])
    spec = [
        ("token_embd.weight", (256, 4), Q6_K),
        ("blk.0.attn_norm.weight", (512,), F32_T),
        ("blk.0.attn_q.weight", (512, 8), Q4_K),
        ("blk.0.attn_k.weight", (256, 4), Q4_K),
        ("output_norm.weight", (512,), F32_T),
    ]
    infos, blobs, offset = b"", [], 0
    for name, dims, tid in spec:
        elems, bbytes = BLOCK[tid]
        n = 1
        for d in dims:
            n *= d
        size = n // elems * bbytes
        data = q4k_attn_q(size) if name == "blk.0.attn_q.weight" else blob(name, size)
        blobs.append((name, dims, tid, offset, data))
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset = (offset + size + ALIGN - 1) // ALIGN * ALIGN
    header = b"GGUF" + struct.pack("<IQQ", 3, len(spec), 5) + meta + infos
    data_start = (len(header) + ALIGN - 1) // ALIGN * ALIGN
    body = bytearray(b"\x00" * offset)
    for _, _, _, off, data in blobs:
        body[off:off + len(data)] = data
    return header + b"\x00" * (data_start - len(header)) + bytes(body), data_start, blobs


def f16_bits(raw2):
    f = struct.unpack("<e", raw2)[0]
    return struct.unpack("<I", struct.pack("<f", f))[0]


def main():
    data, data_start, blobs = build()
    with open(OUT, "wb") as f:
        f.write(data)
    lines = [f"file len={len(data)} fnv={fnv(data):016x} data_start={data_start}"]
    for name, dims, tid, off, blob_bytes in blobs:
        lines.append(
            f"tensor {name} type={tid} dims={','.join(map(str, dims))} "
            f"off={data_start + off} bytes={len(blob_bytes)} fnv={fnv(blob_bytes):016x}")
    q = dict((b[0], b) for b in blobs)["blk.0.attn_q.weight"][4]
    for blk in (0, 5):
        b = q[blk * 144:(blk + 1) * 144]
        lines.append(
            f"q4k blk.0.attn_q.weight block={blk} d_bits={f16_bits(b[0:2]):08x} "
            f"dmin_bits={f16_bits(b[2:4]):08x} scales={b[4:16].hex()} "
            f"qs_fnv={fnv(b[16:144]):016x} head16={b[:16].hex()}")
    emb = dict((b[0], b) for b in blobs)["token_embd.weight"][4]
    lines.append(f"q6k token_embd.weight block=0 d_bits={f16_bits(emb[208:210]):08x} "
                 f"scales={emb[192:208].hex()}")
    for h in [0x0000, 0x8000, 0x3C00, 0xBC00, 0x3555, 0x0001, 0x03FF,
              0x0400, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x2E66]:
        lines.append(f"f16 {h:04x} f32bits={f16_bits(struct.pack('<H', h)):08x}")
    with open(EXP, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT} ({len(data)} B) and {EXP}")


if __name__ == "__main__":
    main()
