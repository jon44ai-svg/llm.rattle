#!/usr/bin/env python3
"""s780 analytic cost: f16 sink-4 overhead vs all-q8/q4 KV.
Qwen3-0.6B: 28 layers x 8 kv-heads x d128 x (K+V)."""
elems = 28 * 8 * 128 * 2
bpt = {"f32": elems * 4, "f16": elems * 2,
       "q8_0": elems * 34 // 32, "q4_0": elems * 18 // 32}
for k, v in bpt.items():
    print(k, v / 1024, "KiB/token")
for q in ("q8_0", "q4_0"):
    extra = 4 * (bpt["f16"] - bpt[q])
    print(f"sink4-f16 extra vs all-{q}: {extra//1024} KiB fixed")
    for ctx in (128, 512, 2048, 4096, 8192, 32768):
        print(f"  ctx{ctx}: overhead {100*extra/(ctx*bpt[q]):.3f}% "
              f"of KV storage and per-token KV read bytes")
