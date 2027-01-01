#!/usr/bin/env python3
"""s853 ARM/realme feasibility spike: synthetic model only.
No phone was run; every input is labelled measured/assumed.
Device: realme 11 Pro+ 5G, Dimensity 7050 (2x A78 @2.6GHz +
6x A55 @2.0GHz), 12 GB LPDDR4X (~17.1 GB/s peak, Jon bench
context), SDOT present, no FEAT_I8MM (Jon device output)."""
GB = 1e9
# Measured/derived from C5-C9 + Paris pod (see README table):
RESIDENT_GB = 2.17      # dense+shared resident (s735)
SHELF_TOTAL_GB = 18.12  # expert shelf-eligible bytes (s735)
PLE_GB = 11.52          # constant PLE shard (C8 manifests)
KV_BYTES_PER_TOK = 184320  # f32 state, real widths (C7)
EXPERT_TOUCHED_MB = 571    # derived: C7 miss ~320MB/tok at f=0.44
DENSE_READ_GB = 1.5     # assumed dense bytes read per decode tok
# Assumptions (labelled, sensitivity-tested below):
USABLE_GB = 8.5         # of 12 GB after OS/apps; NOT measured
WORKSPACE_GB = 0.5
UFS_GBS = (1.0, 2.0)   # sustained random-ish read range, assumed
DRAM_GBS = 12.0         # sustained under peak 17.1, assumed

def shelf(ctx):
    kv = KV_BYTES_PER_TOK * ctx / GB
    avail = USABLE_GB - RESIDENT_GB - kv - WORKSPACE_GB
    return kv, avail, max(avail, 0.0) / SHELF_TOTAL_GB

def tok_s(ctx, ufs):
    kv, avail, f = shelf(ctx)
    miss_mb = EXPERT_TOUCHED_MB * (1 - f)
    t = miss_mb / 1000 / ufs + DENSE_READ_GB / DRAM_GBS \
        + (EXPERT_TOUCHED_MB * f / 1000) / DRAM_GBS
    return f, miss_mb, 1 / t

def neon():
    # SDOT: 16 i8 lanes -> 4 i32 accumulators per instruction.
    # Assume 2 SDOT pipes on A78 (labelled assumption).
    macs_per_core_s = 2.6e9 * 2 * 16
    active_macs = 3e9  # ~A3B active params per token
    return macs_per_core_s / 1e9, active_macs / macs_per_core_s

if __name__ == "__main__":
    print("ARM spike synthetic model [realme tN NOT measured]")
    for ctx in (2048, 8192, 32768):
        kv, avail, f = shelf(ctx)
        print(f"ctx={ctx} kv={kv:.2f}GB shelf_avail={avail:.2f}GB f={f:.3f}")
        for ufs in UFS_GBS:
            f, miss, ts = tok_s(ctx, ufs)
            print(f"  ufs={ufs}GB/s miss={miss:.0f}MB/tok decode~{ts:.2f} tok/s")
    g, t = neon()
    print(f"NEON SDOT A78 ~{g:.0f} GMAC/s/core (2-pipe assumption); "
          f"3B active MAC ~{t*1000:.0f}ms/core/tok: compute not binding, bytes are")
    print(f"PLE {PLE_GB}GB stays on UFS, gather-only per token (row lookup)")
