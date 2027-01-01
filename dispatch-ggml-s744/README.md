# s744 — rat kernel dispatch vs ggml-cpu, per quant/shape

Audit only ($0, no engine/KV/Qwen4/proved change, no downloads, no bench).
Rat side: shipped `engine-v20-residue/` on this branch's base.
ggml side: local source `~/workspace/llama.cpp-b13368` (read-only;
sha `7b923e60af99239b876f33c192b736623ab573cf`). No cross-machine numbers;
any speed claim is deferred to the follow-up rows proposed here.

## Hypotheses

Written before the diff (rule 12). Each is checkable from source alone.

- H1: ggml dispatch is a compile-time ISA ladder (per-arch object
  variants selected by CPU-feature probing at backend load), not a
  per-call/per-shape autotune; shape enters only via a small number
  of thresholds (repack vs plain, tiled vs vec_dot, batch splits).
  Falsified if: per-shape runtime selection tables dominate ggml-cpu.
- H2: rat dispatch is narrower: one shipped quant pair (Q4_K/Q6_K
  class) x two regimes (decode GEMV, prefill GEMM) x ISA tier, with
  shape handled by fixed block sizes, while ggml covers >=10 quant
  formats with a vec_dot each. Falsified if rat ships comparable
  format breadth.
- H3: The largest structural gaps are (a) repack layouts per format
  in ggml vs rat's single repack, (b) ggml tiled matmul for
  prefill shapes vs rat token-blocking, (c) ggml threadpool work
  splitting by shape vs rat fixed split. Falsified if rat already
  matches any of these in shipped code.
- H4: At least half the apparent gaps are already covered by open
  kanban rows (s745/s752/s754/s756/s763/s766/s832-s834 class), so
  net-new rows should be <=4 and each must name a measurable gate.
  Falsified if the diff surfaces >4 uncovered, north-star gaps.

## Method

1. Enumerate rat dispatch points: grep shipped engine for tier/
   shape/quant branching; list entry points per regime.
2. Enumerate ggml-cpu dispatch: traits/repack/tiled/vec_dot tables,
   arch variants, shape thresholds in mul_mat paths.
3. Gap table per quant x shape-class (decode GEMV, small-batch,
   prefill GEMM, logits/embedding rows); mark covered-by-row.
4. Propose next rows only for uncovered gaps, deduped vs board.

## Findings

### Dispatch order

ggml-cpu (mul_mat): extra-buffer traits first (`ggml-cpu.c:1942`
`ggml_cpu_extra_compute_forward`: AMX/KleidiAI/SpaceMIT/repack,
compile-gated, chosen at buffer alloc by CPU feats + shape) ->
tiled (`ggml-cpu.c:1376`, orig layout only, `src0->extra==NULL`)
-> llamafile sgemm attempt -> plain `vec_dot` via per-type traits
table (`vec_dot_type`, `nrows` 1-2). No autotune anywhere; ISA is
compile-time arch objects (`arch/{x86,arm,...}/quants.c`,
`arch-fallback.h` generic) + runtime `ggml_cpu_has_*` gates only
for repack-type choice. All paths run on the threadpool with
shape/thread chunking + work-stealing chunk counter.

rat (shipped residue): per-tensor at load (`repack_one`,
`matvec_q_rep`, `matmat_any`): VNNI TU (foreign C, tier by
`__builtin_cpu_supports`, **auto = widest**, env force) ->
portable repack (Q4 nib64 rows%64, Q6 r32 rows%32) -> orig-layout
int-SIMD -> scalar dequant (cols%256!=0). Prefill: VNNI lane
rungs B=16/8/4/2/1 (ymm cap 8, min_t=4, blocks<=64) else portable
n4/n8/tlane; chunk padded to multiple of 32. Compute is
single-thread (threads only parallelise load/repack).

### Gap table (quant x shape-class)

| axis | ggml-cpu | rat shipped | covered by |
|---|---|---|---|
| formats, plain | ~26 vec_dot (Q*_0/1, Q2-6_K, IQ1-4, TQ, MX/NVFP4, PTQ) | Q4_K, Q6_K only; Q8_0/F16 size-validated then rejected | s745,s747,s754,s756,s762 |
| formats, repack | Q1_0,Q4_0,Q8_0,IQ4_NL,MXFP4 (4x4/4x8/8x8), Q2/4/5/6_K (8x4/8x8), rows%8 or %4 | Q4_K nib64 (rows%64), Q6_K r32 (rows%32), VNNI g16 (rows%16) | s746,s751,s754 |
| formats, tiled | Q2-6_K + IQ1/2/3/4_XS, orig layout, batch>=8, default on (`GGML_CPU_TILED_MM`), 256x256 window, 16 microtile, narrow-K path, 512KB/thread ws | none: prefill needs repack copy or portable tlane | s761 (gate only) -> new s855 |
| decode GEMV T=1 | repack gemv / vec_dot nrows<=2, threaded chunks | VNNI g16/r4 or repack matvec, 1 thread; fused argmax (rat-only win) | s704,s764 (threading) |
| small batch T=2..7 | repack: gemm if rows>3 else gemv tail; tiled off <8; plain vec_dot | decode loop xT, or prefill padded to 32 lanes (min_t=4) | s749 partial -> new s856 |
| prefill T>=8 | tiled (orig) or repack gemm (4-row quantize planes) or llamafile; chunk 256->16 to saturate threads | VNNI lane16/8 token-blocked on repack; chunk 32/64/128 | s696,s710,s761 |
| MoE mul_mat_id | repack + tiled per-expert (batch floor per expert) | none | s749,s800,s807 |
| ragged shapes | repack declines rows%8 -> plain vec_dot (soft cliff); tiled ragged edges | rows%64/32/16, cols%256, blocks<=64 cliffs -> portable int-SIMD (soft) / scalar | new s858 |
| ISA tier pick | compile-time arch + feat-gated repack type; widest-ish | runtime tier, auto widest for both regimes (contra s230: decode ymm, prefill zmm [VM t1]; `docs/DISPATCH-AUTOTUNE-ENGINE.md` policy unimplemented in TU) | s752,s766,s832,s834 (study) -> new s857 |
| activation quant | per-format vec_dot_type (Q8_0/Q8_1/Q8_K/F32), 4-row interleaved quantize in repack | Q8_K only, shared-input quantize-once (rat win), bsums ABI | s748,s757 |
| embedding/logits rows | get_rows dequant; logits = plain mul_mat | embed from repack/TU layout; fused argmax, no logits store (rat win) | s155 blocked |

Upstream tracking note: tiled matmul is no longer an HF patch
(s761's reference) — it is in-tree, default-on, with env kill
switch + FORCE bench switch, and pre-empts plain vec_dot for
K/IQ at batch>=8 whenever weights are not repack-buffered. Any
future ggml pp comparison must state repack on/off + tiled
on/off, or the ratio is uninterpretable. Repack and tiled are
mutually exclusive per tensor (extra!=NULL disables tiled):
ggml pays either repack RSS or per-call tile unpack, never both
— rat currently always pays repack RSS for its fast prefill.

### Next rows (added s855-s858, deduped vs board)

- s855 price orig-layout tiled unpack vs rat repack lane16
  (pp shapes, RSS included); keep >=1.02 or record kill.
- s856 small-T (1..32) crossover map: decode-loop vs lane rungs
  without 32-pad; dispatch threshold table as deliverable.
- s857 per-regime tier pick in TU (decode/prefill separate,
  static table + env force retained); gate gen_sha + paired
  [VM t1] vs widest-auto.
- s858 shape-cliff census: synthetic ragged rows/cols/blocks
  vs aligned, per fallback rung; fix only cliffs >10% on
  plausible Qwen shapes.

## Hypotheses checked

- H1 held: no autotune; compile-time arch + feat/shape gates,
  thresholds are repack-type, tiled batch>=8, gemm rows>3,
  chunk sizing. Shape enters more than "small number" via
  chunking, but never as a measured selection table.
- H2 held: rat = 2 formats x 2 regimes x tier; ggml ~26 plain
  vec_dot formats, 9 repack, 13 tiled.
- H3 held with correction: (a) yes, (b) tiled is orig-layout
  (no repack) — bigger structural difference than hypothesised,
  (c) yes, rat compute single-thread vs ggml threadpool chunks.
- H4 held: most gaps covered (table); 4 net-new rows, each with
  a measurable gate. No bench run, so no speed hypothesis tested.
