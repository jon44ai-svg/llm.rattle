# s744 — rat kernel dispatch vs ggml-cpu, per quant/shape

Audit only ($0, no engine/KV/Qwen4/proved change, no downloads, no bench).
Rat side: shipped `engine-v20-residue/` on this branch's base.
ggml side: local source `~/workspace/llama.cpp-b13368` (read-only;
exact sha recorded below after inspection). No cross-machine numbers;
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

(TBD after diff)

## Hypotheses checked

(TBD)
