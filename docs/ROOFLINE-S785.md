# Roofline per machine (s785, feeds s750)

Decode is memory-bound (~1 FLOP/byte): every token streams almost
every weight once, plus the whole KV cache for attention.

    tok/s <= measured_BW / bytes_per_token
    bytes_per_token = weight_bytes + ctx * layers * kv_heads
                      * head_dim * 2 (K+V) * kv_elem_bytes

Tool: `tools/roofline.py MODEL.gguf --bw-gbs X --ctx ... --tok-s name=N`
(parses the GGUF tensor table; weight bytes exact, tied head once).
BW and tok/s in one % -of-roof number must be same machine + threads;
no cross-machine ratios anywhere below (CLAUDE rules 11/14). Machines
with tok/s evidence but no same-machine BW measurement get effective
GB/s only — that is the honest ceiling statement until BW is measured
there (s750 adds this line to every decode bench report).

## Hypotheses (pre-registered 2027-01-01, before the BW run)

- H1: single-thread read BW [VM EPYC-9D25 t1, taskset, 256 MiB buffer,
  best of 5] lands 8–20 GB/s. Why: one Zen core streaming from DRAM
  through a shared/virtualised memory system; ggml vec_dot bar in
  CLAUDE rule 8 is ~11.4/13.8 GB/s Q4_K/Q6_K.
- H2: weight bytes/token for Qwen3-0.6B Q4_K_M ≈ 0.39 GB (file
  396,705,472 B minus metadata/alignment), so roof at H1 BW is
  ~20–50 tok/s [VM EPYC-9D25 t1] at ctx128; KV (f32) adds <2% at
  ctx128 and ~7% at ctx512.
- H3: shipped-engine decode effective BW on existing evidence is
  8–13 GB/s on every machine measured so far (fair6 [VM t1 legacy
  host], s648 [GH Actions t1 Xeon 6975P-C], 1.7B [VM t1 legacy]),
  i.e. decode sits at roughly half to two-thirds of a plausible
  single-core DRAM roof — headroom is bandwidth efficiency
  (prefetch/repack), not FLOPs.
- H4: ggml effective GB/s exceeds ours where it wins decode
  (fair6, 1.7B) and trails where we win (s648 ctx512) — same
  bytes/token, so % -of-roof ordering == tok/s ordering; the roof
  adds an absolute ceiling, not a new ranking.
- H5: at ctx4096 f32 KV is >=35% of bytes/token for 0.6B, so
  long-context decode gains must come from KV bytes (f16/q8 KV)
  or KV layout, not weight kernels. (Arithmetic, checked by tool.)

Exactness/KL: no engine change; accounting only. Gate per s785 row:
hypotheses first, ctx-labelled, paired vs shipped where run; no
keep/kill perf claim is made (docs/tool row).
