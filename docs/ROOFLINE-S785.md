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

## Measured BW [VM EPYC-9D25 t1] (2027-01-01)

2 GiB buffer, taskset -c 1, best of 7, two runs: read (64 B stride)
21.30 / 21.97 GB/s; memcpy read+write traffic 22.44 / 23.78 GB/s.
A 256 MiB buffer read 34.0–37.6 GB/s — L3-inflated (32 MiB L3 per
instance, shared), discarded; roofline BW must use DRAM-sized buffers.
Roof at 22.0 GB/s read, Qwen3-0.6B Q4_K_M, f32 KV: ctx128 52.4,
ctx192 50.6, ctx512 43.3, ctx4096 16.5 tok/s. No decode run on this
host in this row, so no % -of-roof claimed here; first s750 report on
this host fills it.

## Bytes/token (exact, from GGUF tensor table via tools/roofline.py)

Qwen3-0.6B Q4_K_M: weights 390,753,280 B/token (Q4_K 214.7 MB +
Q6_K 175.8 MB + F32 0.3 MB; tied head counted once). KV f32
229,376 B per ctx token (28 layers x 8 kv-heads x 128 dim x 2 x 4 B);
f16 half that. Totals f32: ctx128 420.1 MB (KV 7.0%), ctx512
508.2 MB (23.1%), ctx1024 625.6 MB (37.5%), ctx4096 1330.3 MB
(70.6%). ggml default f16 KV: ctx512 total 449.5 MB (KV 13.1%) —
our f32 KV moves 13% more bytes/token at ctx512, which the
effective-GB/s comparison below credits.

## Effective GB/s from existing evidence (per machine, no cross ratios)

Decode gen128 after pp128 => mean ctx192. Effective = tok/s x
bytes/token (ours f32 KV, ggml f16 KV). Same-machine BW was not
measured on these hosts, so % -of-roof is not claimed; the
effective-GB/s ratio ours/ggml equals the % -of-roof ratio on that
machine (shared denominator).

| machine | ours tok/s -> eff GB/s | ggml tok/s -> eff GB/s | eff ratio |
|---|---|---|---:|
| [VM t1 legacy host] fair6 kvauto vs ggml b13368 | 30.55 -> 13.28 | 39.50 -> 16.30 | 0.815 |
| [GH Actions t1 Xeon 6975P-C] s648 residue vs ggml, ctx192 | 22.17 -> 9.64 | 20.35 -> 8.40 | 1.148 |
| [GH Actions t1 Xeon 6975P-C] s648 ctx512 | 19.45 -> 9.88 | 14.29 -> 6.42 | 1.539 |
| [VM t1 legacy host] Qwen3-1.7B Q4_K_M (approx, file-size weights) | 12.07 -> ~13.9 | 15.61 -> ~18.0 | ~0.77 |

Reading: best observed decode moves ~16–18 GB/s (ggml, legacy VM);
ours 9.6–13.3 GB/s depending on host. Against the only measured
single-core DRAM read roof here (22.0 GB/s [VM EPYC-9D25 t1], a
different host — illustrative arithmetic only, not a ratio claim),
decode kernels everywhere sit well under the streaming ceiling:
headroom is bandwidth efficiency (repack/prefetch/layout) and, at
ctx>=512, KV bytes (f16 KV alone cuts bytes/token 11.6% at ctx512).

## Hypotheses checked

- H1 FAILED high: read BW 21.3–22.0 GB/s [VM EPYC-9D25 t1] vs
  predicted 8–20. Single Zen core streams faster than the ggml
  vec_dot bar suggested; kernel eff BW, not DRAM, is the gap.
  (256 MiB buffer trap: 34–37.6 GB/s L3-inflated, discarded.)
- H2 weight HELD (0.391 GB), roof FAILED high as a consequence
  (52.4 tok/s @ctx128 vs 20–50), KV share FAILED: 7.0% @ctx128 /
  23.1% @ctx512 vs predicted <2% / ~7% — 229 KB per ctx token of
  f32 KV is not a rounding term even at short ctx.
- H3 PARTLY: ours 9.6–13.3 GB/s eff (predicted 8–13, held);
  ggml reaches 16.3–18.0, above the band.
- H4 HELD: eff-GB/s ordering == tok/s ordering per machine; roof
  adds the absolute ceiling. Note eff ratio > tok/s ratio for us
  (f32 KV bytes credited): s648 ctx512 1.539 eff vs 1.366 tok/s.
- H5 HELD, stronger: f32 KV is 70.6% of bytes/token @ctx4096.
  Long-ctx decode is a KV-bytes problem first.

Next: s750 wires `tools/roofline.py` output (bytes/token, eff GB/s,
% of same-host measured BW) into every decode bench report; measure
BW on each bench host in the same session as the decode run.
