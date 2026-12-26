#!/usr/bin/env python3
"""Sparse ~418 MB synthetic GGUF (one big Q4_K tensor) for RSS timing.
Zeros via truncate: measures allocation+read+touch, not disk throughput."""
import struct, sys
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/gguf-arena-big.gguf"
blocks = 2_900_000
size = blocks * 144
def s(t):
    r = t.encode(); return struct.pack("<Q", len(r)) + r
meta = s("general.alignment") + struct.pack("<II", 4, 32)
name = "blk.0.attn_q.weight"
info = s(name) + struct.pack("<IQQIQ", 2, 256, blocks, 12, 0)
header = b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + meta + info
data_start = (len(header) + 31) // 32 * 32
with open(out, "wb") as f:
    f.write(header + b"\x00" * (data_start - len(header)))
    f.truncate(data_start + size)
print(f"{out}: {data_start + size} bytes, data_start={data_start}")
