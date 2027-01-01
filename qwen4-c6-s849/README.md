# Qwen4 tier C6 long context (s849, local/synthetic legs)

Plan: `docs/qwen4-tier-c5-c10-plan.md` C6. This dir holds the
local/synthetic legs only; the pod leg (real-file needle/retrieval +
perplexity-vs-position + QSA overlap vs ggml at 8k/32k/128k, paired
pp bench) is NOT approved and parked in the README tail with its cap.
Shipped engine untouched; no promotion; foreign-C not taken.

Real geometry (header-summary, Paris file): 40 layers = 30 gated
delta-net + 10 full QSA, compress ratio 4, indexer top_k 2048
(keep 512 blocks = 2048 cells + incomplete tail), indexer 4x128,
nq 16 / nkv 2 / d 256, ssm nk 16 / nv 32 / state 128 / conv 4,
context_length metadata 1048576. Paris exercised ~46 tok: top-k
never bound. C6 local legs exercise the binding regime at real
ctx counts (8192 / 32768 / 131072) with scaled widths (VM RAM:
MemAvailable ~0.45 GiB at start), preserving ratio/top-k/ctx so
selection pressure (blocks kept / blocks total) is the real one:
1/4 at 8k, 1/16 at 32k, 1/64 at 128k.

Legs (`longctx.py` semantics mirror `engine-qwen4/oracle.py`
qsa_selection + linear_layer delta update, NEOX half-split RoPE
per s736; `check_longctx.py` is the CI gate, stdlib only):

1. QSA correctness at depth: incremental pooled-cache selection
   (chunked prefill, chunk 128/1024/8192) == brute-force recompute
   from raw indexer keys, selected cell sets bitwise identical at
   8k/32k/128k; selected count == min(ctx, 2048) + tail bound.
2. Retrieval needle synthetic: planted needle block (indexer key
   aligned with query, distinctive value) at 10%/50%/90% depth is
   selected and attention over selected cells retrieves it
   (argmax score = needle cell) at every ctx; negative control
   (anti-aligned needle) is dropped at 128k, proving top-k binds.
3. Delta-net state drift long-gen: 8192 teacher-forced steps,
   f32-rounded state (candidate precision) vs f64 reference;
   output rel-err per 1024-step bucket flat (last <= 2x first,
   absolute bound), state norm bounded, checkpoint/restore at
   step 4096 bitwise-identical continuation, chunked == single.
   Exact-recall invariant: decay=1, beta=1, unit k => S k == v.
4. KV/state memory accounting at real geometry, ctx
   8k/32k/128k/1M: KV (K+V, f16 and f32), indexer raw + pooled,
   delta-net state + conv window (ctx-constant), totals; formula
   validated against actual scaled allocations (exact bytes).
   Named rejects beyond limits: ctx > context_length, ctx <= 0,
   top_k % ratio != 0, needle pos >= ctx, memory budget exceeded
   (named, with needed vs cap bytes) instead of OOM.
5. Ctx scaling bench synthetic (`bench_scaling.py`, results.txt):
   QSA selection scoring vs ctx, attention over selected cells,
   delta-net step; labelled [VM host t1 contended], median reps,
   no ggml ratio, no speed claim.

## Hypotheses

Written before running any C6 experiment (CLAUDE rule 12).

- H-C6.1 selection equivalence: chunked-prefill incremental
  selection == brute-force selection bitwise at 8k/32k/128k for
  chunk 128/1024/8192, and |selected| <= 2048 + 3 (tail) once
  ctx > 2048. Falsifier: pooled-cache/block-boundary bug at depth
  (block completing inside a chunk scored differently).
- H-C6.2 needle: aligned needle selected + retrieved (argmax) at
  10/50/90% depth for all three ctx; anti-aligned needle dropped
  at 128k. Falsifier: RoPE at large pos rotates the aligned key
  out of the top-512 blocks (pos up to 131072, theta 1e7), or
  distractor score tail at 32768 blocks beats the needle.
- H-C6.3 drift: f32-state vs f64-reference output rel-err bucket
  means stay flat over 8192 steps (last/first <= 2, max bucket
  rel-err < 1e-3) and state Frobenius norm stays bounded
  (< 4x its step-1024 value); checkpoint/restore bitwise.
  Falsifier: recurrent error compounding (KU9) shows as growing
  bucket error even at scaled width.
- H-C6.4 memory: real-geometry accounting shows KV+indexer, not
  delta-net state, dominates at depth (state ctx-constant ~60 MiB
  f32; KV f16 + indexer f32 at 128k > 3 GiB), i.e. QSA bounds
  attention compute, not KV storage. Formula == allocated bytes
  exactly on scaled arrays. Falsifier: arithmetic slip vs oracle
  state shapes (new_state: S nv x sd x sd per recurrent layer,
  K/V/idx_raw per full layer per token).
- H-C6.5 scaling shape [VM EPYC-9D64 t1 contended, synthetic
  widths]: selection scoring time ~linear in ctx (128k/8k ratio
  8-24x for 16x ctx), attention-over-selected ~flat (ratio
  0.5-2x), delta step ctx-independent. Falsifier: hidden
  superlinear term (e.g. sort of all blocks dominating, or
  tail handling O(ctx) per step beyond scoring).

## Hypotheses checked

(Pending run.)

## Parked pod leg (needs Jon cap)

Real-file at 8k/32k/128k: needle/retrieval + perplexity-vs-position
candidate vs ggml same prompts, QSA selection overlap vs ggml
indexer, delta-net teacher-forced KL vs position to 2k+ gen,
paired pp128@8k / pp512@32k, RSS vs memory model within 10%.
Plan price: pod ~$0.60-1.50 (cpu3g-16 class ~$0.64/hr; candidate
prefill at depth is the cost driver, 128k may force 32k priced
ceiling). NOT approved; no spend without Jon. Gate when run:
retrieval within noise of ggml per depth, KL/position flat,
RSS model within 10%.
