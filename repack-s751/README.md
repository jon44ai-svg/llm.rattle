# repack-s751 — weights once per batch, not once per token-block

Row s751 (refill H ref #8, ik_llama PR #525 on-the-fly Q8_1_R8
repack, ~50% pp gain there for batches >=32): "For prefill,
repack weights once per batch instead of per-token unpack".

## What shipped already does (finding, before experiments)

Shipped `engine-v20-residue` already repacks weights once at
load: `vnni_prefill_create` converts decoded Q4_K/Q6_K into
lane=row u8 `w[g16][block][gc64][lane16][4k]` plus lane-major
sc/mn/d/dmin, shared with decode (one copy). Prefill `lane16`
loads each 64B weight vector once and reuses it across 16
tokens (`vpdpbusd` vs per-token broadcast act chunk). There is
no per-token weight unpack left on the VNNI prefill path, and
an ik-style requantizing repack (Q8_1_R8) would change
numerics and break the exact gen_sha gate — not attempted.

What does repeat per batch: `vnni_prefill_matmat_bs` loops
token-blocks outer, row-groups inner. At default chunk=128,
pp128 is one matmat call per tensor with T=128 = 8 token
blocks, so the full repacked weight matrix is re-streamed
8x per matmat while the 16-token activation slice stays hot.
Candidate (ponytail, loop swap only): row-group outer,
token-block segments inner — each 16-row weight tile
(16*cols B = 16-48KB) is loaded once per batch and reused
across all 8 token blocks from L1/L2; activation slices
stream from L2 instead. Per-output-element arithmetic and
order are unchanged, so results are bitwise identical by
construction. Pad-rung tail path ({3,5,6,7}) unchanged.
Decode TU, KV, qwen4, proved crates untouched. Foreign-C TU
remains UNPROVED; no proof weakened, no promotion (Jo's
call), notebook rule 11 not triggered unless adopted.

## Hypotheses

Written/committed before any build or bench (rule 12). Host
[VM EPYC-9D25 t1], taskset cpu3, pp128/gen128 `--vnni auto`,
paired interleaved AB/BA vs shipped-residue ctl built from
same tree, bench flock, loadavg recorded; parallel night
lanes => contention expected, paired median only, absolutes
unquotable. Model Qwen3-0.6B-Q4_K_M.gguf sha256[:16]
ac2d97712095a558.

- H1 identity [VM EPYC-9D25 t1]: BIT-identical — gen_sha
  `6f9867799d6f` pp128/gen128 in `--vnni` off/auto/prefill/
  decode/all, f16 auto `4a9dee8c4031`, Paris every mode.
  Why: loop-order only; each output element sums the same
  integer S/M and f32 epilogue terms in the same order.
- H2 prefill [VM EPYC-9D25 t1]: paired pp128 median
  **1.00-1.08x**, keep only >= **1.02x** else kill-record.
  Why the range: TU is 71% of pp (s699 profile); weight
  DRAM/L3 traffic per matmat drops 8x, but instruction count
  is unchanged and qs locality worsens (L1-hot slice ->
  L2 stream), so if lane16 is vpdpbusd/broadcast-bound the
  gain is ~1.00 and the row dies honestly.
- H3 decode [VM EPYC-9D25 t1]: paired decode median
  **0.99-1.01x** (decode TU untouched; sanity only,
  contention may widen the range).
- Load gate: loadavg >= 2 => paired ratios only.
