#!/usr/bin/env python3
"""s443 Qwen4 expert-shelf arithmetic. Design only: no model, no disk,
no machine measured. Scenario A is an illustrative 30B-A3B-class MoE
shape, NOT documented Qwen4 dims (none exist in-repo). Rerun with real
GGUF shapes when download is authorised (gate G1). GB = 1e9 B.
"""
P_TOTAL, P_ACTIVE = 35e9, 3e9          # from the "35B-A3B" name
L, E, K, H, M = 48, 128, 8, 2048, 768  # scenario A proxy shape
BPW = {"Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5}
GB = 1e9

def gb(params, bpw): return params * bpw / 8 / GB

print("== file / active bytes ==")
for q, b in BPW.items():
    print(f"{q}: file {gb(P_TOTAL,b):.1f} GB  active/token {gb(P_ACTIVE,b):.2f} GB")

exp_params = 3 * H * M                       # gate+up+down, one expert, one layer
pool_params = L * E * exp_params
print(f"\n== scenario A geometry L={L} E={E} k={K} h={H} m={M} ==")
print(f"expert params {exp_params/1e6:.2f}M  pool {pool_params/1e9:.1f}B params"
      f"  non-expert {(P_TOTAL-pool_params)/1e9:.1f}B")
for q, b in BPW.items():
    print(f"{q}: expert {gb(exp_params,b)*1000:.2f} MB  pool {gb(pool_params,b):.1f} GB"
          f"  routed/token {gb(L*K*exp_params,b):.2f} GB")

routed_q4 = gb(L * K * exp_params, BPW["Q4_K"])
pool_q4 = gb(pool_params, BPW["Q4_K"])
print(f"\nrouted Q4 {routed_q4:.2f} GB/token; dense+shared+head remainder"
      f" {gb(P_ACTIVE,BPW['Q4_K'])-routed_q4:.2f} GB/token")

print("\n== cache fraction sensitivity (Q4 pool) ==")
for cache in (4, 5, 6, 8, 9, 10, 12):
    print(f"cache {cache:2d} GB  f = {cache/pool_q4:.2f}")

print("\n== DRAM decode ceiling Q4 (active 1.69 GB/token) ==")
for name, bw in (("[VM t1] measured triad", 38.10), ("PC assumed eff.", 25),
                 ("phone assumed eff.", 12)):
    print(f"{name}: {bw} GB/s -> {bw/gb(P_ACTIVE,BPW['Q4_K']):.1f} tok/s")

print("\n== disk-bound decode ceiling Q4: tok/s = BW_disk / ((1-hit)*routed) ==")
print("hit   missGB/tok  misses/tok | 0.5GB/s 1GB/s 2.5GB/s 5GB/s")
for hit in (0.31, 0.55, 0.75, 0.90):
    miss = (1 - hit) * routed_q4
    row = "  ".join(f"{bw/miss:6.1f}" for bw in (0.5, 1, 2.5, 5))
    print(f"{hit:.2f}  {miss:.2f}        {L*K*(1-hit):6.0f}     | {row}")

print("\n== serial-stall latency ceiling (parallel within layer) ==")
exp_mb = gb(exp_params, BPW["Q4_K"]) * 1000
for bw in (0.5, 1, 2.5, 5):
    stall_ms = L * exp_mb / (bw * 1000) * 1000
    print(f"disk {bw} GB/s: stall {stall_ms:.0f} ms/token -> {1000/stall_ms:.1f} tok/s")

print("\n== queue depth to sustain BW, req = one expert ==")
for bw in (1, 2.5, 5):
    for t_ms in (0.1, 1, 10):
        print(f"BW {bw} GB/s latency {t_ms} ms: QD = {bw*GB*(t_ms/1000)/(exp_mb*1e6):.2f}")

print("\n== prefill: experts touched/layer and disk ceiling Q4 ==")
for B in (16, 32, 64, 256, 512, 1024, 2048):
    touched = E * (1 - (1 - K / E) ** B)
    print(f"B={B:5d}: touched {touched:6.1f}/{E} ({touched/E:.0%})"
          f"  pool-read {pool_q4*touched/E:.1f} GB/chunk"
          f"  ceiling @1GB/s {B/(pool_q4*touched/E):.0f} tok/s"
          f"  @2.5GB/s {2.5*B/(pool_q4*touched/E):.0f} tok/s")

print("\n== cold-start warm preload ==")
for cache, bw in ((9, 2.5), (5, 1)):
    print(f"preload {cache} GB @ {bw} GB/s = {cache/bw:.1f} s")
