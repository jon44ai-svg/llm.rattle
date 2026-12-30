# s733 — QSA selection semantics: s115/engine-qwen4 vs llama.cpp b13368

Wave-2 lane A. Synthetic only: the s727 gate fixture
(`qwen4-synth-gate/`, s115 geometry seed 115, top_k=8, compress=2,
indexer heads=2 dim=32, rope_dim=16 sections [3,3,2,0]) and the
prebuilt llama.cpp **b13368** (`7b923e60a`,
`~/workspace/tools/llama.cpp-prebuilt/llama-b13368/llama-server`,
already local, no download/build). No real Qwen4 file, no speed
claim. Shipped `engine-v20-residue` untouched.

Wave-1 finding (s727 README H7): llama greedy vs s115 reference
agrees 7/16 (prompt `2,10,20,30`, diverges gen idx7: llama 64 vs
ref 85) and 6/16 (prompt `2,7,99,5,64,1`, idx6: 51 vs 49); dense
variant (top_k=1024) agrees 15/16. Divergence starts only once
QSA top-k binds (first block drop at pos 9: 5 blocks, keep 4).

Code read before hypotheses: `archive/qwen4-synth-s115/model.py`
`qsa_selection`, `engine-qwen4/README.md` QSA paragraph +
`oracle.py:qsa_selection` (identical semantics), llama.cpp
`src/models/qwen4exp.cpp` `build_qsa_sel/build_qsa_mask`
(+ `llama-memory-hybrid-idx.cpp` kpool layout/mask/tail,
`ggml-cpu/ops.cpp` lightning-indexer + top_k) at local HEAD
`2d190d496`; `git diff 7b923e60a..HEAD` on those files shows no
QSA-semantics change (kv-offload/reserve/shared-cells only), so
HEAD source is a valid read of b13368 behaviour for this lane.
On paper both sides say: pooled = RMSNorm(mean raw keys) roped at
block first position; q RMSNorm+rope at query pos; score =
sum_h relu(q_h.pooled)/sqrt(idx_dim); keep top top_k/ratio=4
blocks + incomplete tail; block visible from its last member.
So the divergence is in a detail one side implements differently
than its own description, or in execution path (mask/fused/
cache dtype/prefill batching), not in the headline algorithm.

## Hypotheses

Written before running any experiment in this lane (CLAUDE rule
12). Metric throughout: greedy agreement count /16 per prompt
[VM Xeon-8321HC t1] against (a) llama b13368 default server run
and (b) s115 reference, plus exact first-divergence token.
Pass line for "root cause found": one named variant reproduces
llama's full greedy sequence 16/16 on **both** prompts (or a
llama flag change restores 16/16 agreement with s115), while
baseline s115 stays at 7/16 + 6/16.

- H1 (reproduction): rerunning s727's method (llama-server
  b13368, `-t 1 --no-warmup`, temperature 0, raw token prompts)
  reproduces exactly 7/16 and 6/16 with divergence tokens
  64-vs-85 and 51-vs-49. Why: deterministic greedy, same binary
  and fixture bytes (sha256 c232d25d...). If H1 fails, wave-1
  numbers were environment-dependent and everything below is
  re-based on the new sequences.
- H2 (not ties / not score scale): tie-break flip (higher block
  first) and positive score rescaling (drop 1/sqrt, mean over
  heads) change nothing (still 7/16, 6/16 vs llama): scores are
  continuous f32/f64 sums, exact ties at the cut are
  measure-zero, and ggml `top_k` (`std::partial_sort`, unstable)
  only reorders equal scores. Expected min cut-gap along the
  reference trajectory > 1e-4. Why it matters: kills two of the
  named candidate causes cheaply.
- H3 (execution path, llama side): at least one llama server
  flag that changes only execution, not semantics — flash
  attention off, KV cache f32 instead of default f16, or
  token-by-token batching (`-b 1 -ub 1`, no multi-token prefill
  ubatch) — changes llama's greedy sequence. If one restores
  16/16 vs s115, the cause is that path (f16 KV/mask rounding,
  fused top-k-mask/row-list op, or pooled-key scatter/gather
  ordering inside a prefill ubatch), i.e. a llama.cpp deviation
  from its own stated semantics at this geometry. Expected
  direction: batching is my prime suspect (pooled keys are
  scattered into cache rows and gathered in the same graph;
  prompt ubatch completes blocks the same graph scores), f16
  second (dense variant agreed 15/16 through the same f16 KV,
  so pure KV rounding should already have shown there).
- H4 (semantic variant, s115 side): if H3 changes nothing, one
  single-change semantic variant of s115 `qsa_selection`
  reproduces llama 16/16 both prompts. Candidate set, in prior
  order: (a) pooled RoPE position = block **last** member
  (rep row) instead of first; (b) block visibility lag — a
  block completing at pos is not selectable until pos+1 (its
  cells ride as tail / are dropped at completion step);
  (c) tail excluded, or tail charged against the budget
  (keep 4 blocks only when tail empty, else 3+tail);
  (d) budget = top_k blocks (8) or top_k cells incl. tail
  variants; (e) block alignment offset by one (first token
  always kept, blocks [1,2],[3,4],...); (f) pooled key from
  mean of normed/roped raw keys, or sum instead of mean
  (norm makes sum==mean up to eps, so expect no change);
  (g) q/k norm swap or one norm dropped; (h) no ReLU, or ReLU
  after head sum; (i) RoPE over full indexer dim (32) instead
  of rope_dim 16, NEOX half-split pairing instead of
  interleaved, or no RoPE on pooled/q. Why: each is a place
  where llama's graph code (mask construction, rep-row pooled
  cache, `build_rope` vs `build_rope_indexer`, lightning
  indexer) could silently differ from the comment-level spec
  s115 was written from.
- H5 (selection-level, not logit noise): along the reference
  trajectory, the first position where top-k binds (pos 9) has
  a cut-gap large enough (> 1e-3) that f32-vs-f64 score noise
  cannot flip the selected set; i.e. llama genuinely selects a
  different cell set at some pos in 9..11, not a rounding flip.
  Checked from recorded per-position block scores.
- H6 (verdict shape): exactly one of — (1) s115/engine-qwen4
  wrong: H4 variant matches llama and llama's code/comments
  support that reading as the intended semantics -> patch file
  here, coordinator applies + re-gates; (2) llama.cpp
  deviation: H3 flag restores agreement, or H4 variant matches
  llama but contradicts llama's own stated semantics (named
  behaviour pinned with fixture evidence); (3) inconclusive:
  no variant/flag reproduces llama, missing evidence stated
  precisely (would need per-position selection dump from inside
  llama, e.g. cb() tensor dump of indexer_score/top_k).

Gate: `python3 -I qsa-qwen4-s733/check.py` (repo root or dir).
It rebuilds the gate fixture in a temp dir (never writes into
`qwen4-synth-gate/`), runs llama-server b13368 flag variants,
runs the s115 semantic-variant sweep in f64, and prints counts.
Raw output in `results.txt`. Synthetic results labelled
synthetic; no real-model or speed claim.

## Investigation

All runs [VM Xeon-8321HC t1], synthetic fixture only, raw output
`results.txt` (`python3 -I qsa-qwen4-s733/check.py`, ~54 s).
llama binary: prebuilt b13368 `llama-server` already local; no
download, no llama build.

1. **Reproduction + execution flags.** Default server run
   reproduces wave-1 exactly: 7/16 + 6/16, divergence tokens
   64-vs-85 and 51-vs-49. `-fa off`, `-ctk/-ctv f32`, both,
   `-ub 1` (token-by-token graphs), and all combined produce
   byte-identical greedy sequences. Flash-attention row lists,
   fused top-k mask, f16 KV, and prefill-ubatch pooling order
   are therefore not the cause. (`-b 1 -ub 1` aborts in llama
   `llama-context.cpp:3027` GGML_ASSERT; `-ub 1` alone is the
   token-by-token route.)
2. **The dense regime was never logit-exact.** Teacher-forced
   along the reference trajectory (`n_probs=128` logprobs vs
   s115 f64), original fixture: max|dlogprob| = 0.73 at pos0,
   0.22 at pos3, 0.14-0.38 through pos10 — everywhere, including
   positions where QSA keeps every cell. Wave-1's "exact through
   dense positions, diverges once top-k binds" was an argmax
   illusion: logit error ~0.2 from the start, argmax flips only
   when a top-2 gap gets small, which happened to be at
   pos10/11. Dense-variant 15/16 agreement has the same caveat.
3. **Q8_0 activation quantization is the dominant term.**
   Rebuilding the fixture with identical dequantized values but
   different tensor types: all-F32 -> greedy [8/16, **16/16**],
   teacher pos0 max|dlogprob| 4e-5; Q8_0->F32 only -> same
   [8/16, 16/16]; BF16->F32 only -> unchanged [7/16, 6/16].
   Mechanism: ggml CPU Q8_0 matvec quantizes the activation row
   to Q8_0 (`ggml-cpu.c` type traits: `from_float =
   quantize_row_q8_0`, `vec_dot = ggml_vec_dot_q8_0_q8_0`).
   s115/engine-qwen4 dequantize weights and compute in f64/f32
   with exact activations. At synthetic hidden=64 (two Q8_0
   blocks per row) activation quantization error is huge
   relative to the model; at real hidden=2048 it is the usual
   ggml Q8_0 numeric noise, not a semantics difference. The
   indexer projections are BF16, so QSA scoring itself was
   never the quantized part — the trunk around it was.
4. **QSA selection semantics match s115.** With Q8_0 numerics
   removed, prompt2 greedy is exact 16/16 through 12 binding
   positions (blocks dropped at every pos >= 9), and no
   single-change semantic variant (30 swept: tie flip, pooled
   RoPE last/mid/block-index, visibility lag, tail
   excluded/in-budget, budget=top_k blocks, alignment offset,
   pooled mean-of-normed/roped, sum, norm swap/drop/after-rope,
   no-ReLU/ReLU-after-sum/max-head, RoPE full-dim/NEOX/none,
   keep-oldest/newest) reproduces llama's original sequences.
   Code read agrees: llama `build_qsa_sel/build_qsa_mask` +
   kpool layout implement exactly the s115 description
   (mean-pool, RMSNorm, RoPE at first member — text positions
   [p,p,p,0], pooled pos [first, ext.y, ext.x, first] with
   ext.y=ext.x=first for text — ReLU head-sum/sqrt(dim) via
   lightning indexer, top top_k/ratio blocks + tail, block
   visible from last member). Exact-zero score ties do occur
   (ReLU-dead blocks; cut ties at prompt1 pos12, prompt2
   pos10/16), and ggml `top_k` partial_sort tie order is
   unspecified vs s115 lower-block-first — a real but
   second-order divergence source in the zero-score regime,
   not the cause here (first-divergence cuts had gaps
   0.53/0.48).
5. **Residual: a stateful trunk logit diff, not QSA.** Even
   all-F32 + fa_off + KV-f32 + ub1, teacher max|dlogprob| is
   4e-5 at pos0 but 0.15 at pos1, 0.09 at pos3, 0.17 at pos9.
   It persists identically with QSA disabled two ways
   (top_k=1024 and compress_ratios=0: identical diffs by pos)
   and with PLE removed (tensors+metadata: pos1 0.06, still
   >> f32 noise). It flips prompt1 greedy at gen8 in the
   all-F32 run. So a second llama-vs-s115 difference lives in
   a stateful trunk component (delta-net conv/state, attention
   KV path, or HC state handling are the remaining candidates;
   PLE and QSA are excluded). Localizing it needs per-layer
   tensor dumps from inside llama at pos1 (cb() names exist:
   e.g. `indexer_score`, linear-attn outputs) against s115
   intermediates — that is a new row, not s733: it is not QSA
   selection semantics, and engine-qwen4 matching s115 means
   the engine inherits whichever side is wrong there.

## Hypotheses checked

| # | Predicted | Measured [VM Xeon-8321HC t1] | Verdict |
|---|---|---|---|
| H1 | reproduce 7/16+6/16, tokens 64/51 | exact, both prompts | held |
| H2 | tie flip / rescale change nothing; cut gaps >1e-4 | both variants identical sequences; but exact-zero cut ties exist (ReLU-dead blocks) at pos12 / pos10,16 — first-divergence cuts gap 0.53/0.48 | partly held (ties real, not the cause) |
| H3 | an execution flag changes llama greedy; batching prime suspect | fa_off, kv_f32, ub1, all combined: sequences identical | failed — execution path exonerated |
| H4 | one semantic variant reproduces llama 16/16 both | 30 variants swept, none exact; best vs_llama [11,6] budget=top_k blocks | failed — s115 selection semantics are not the divergence |
| H5 | cut gap at first binding pos >1e-3, genuine different cell set | gaps large (0.53/0.48) but premise false: logits already differ ~0.2 in dense regime, so no selection difference is needed to explain the flip | failed (finding: argmax illusion) |
| H6 | verdict (1)/(2)/(3) | (2) llama.cpp deviation, named below; residual trunk diff precisely scoped | held as (2) |

## Verdict

**(2) llama.cpp deviation — QSA selection semantics in
s115/engine-qwen4 are correct as implemented; do not patch
them.** Named behaviours, with fixture evidence in
`results.txt`:

- **ggml Q8_0 activation quantization** (dominant): Q8_0-weight
  matvecs quantize activations to Q8_0 in ggml CPU; at
  synthetic hidden=64 this alone produces max|dlogprob| ~0.73
  at pos0 and the 7/16+6/16 greedy divergence. Removing only
  Q8_0 (same dequantized values as F32) restores prompt2 to
  exact 16/16 through the QSA-binding regime and pos0 to 4e-5.
  This is expected ggml numerics at real scale, amplified by
  the synthetic geometry — the s727 gate's llama cross-check
  should either use an all-F32 fixture variant or treat llama
  greedy agreement as argmax-only with ~0.2 logit tolerance,
  never as QSA-semantics evidence.
- **Unspecified zero-score tie order** in ggml `top_k`
  (partial_sort) vs s115 lower-block-first: real when ReLU
  kills all indexer heads for several blocks (observed cut
  ties), worth remembering for real-file comparisons, not the
  cause of this divergence.
- **Residual stateful trunk diff** (pos1 onward, ~0.06-0.17
  max|dlogprob| all-F32, QSA/PLE excluded): unresolved,
  precisely missing evidence is a per-layer llama tensor dump
  at pos1 vs s115 intermediates. Recommended coordinator
  follow-up row (trunk semantics, not QSA); until then
  prompt1 all-F32 agreement is 8/16 and full 16/16 llama
  agreement should not be used as a gate for engine-qwen4.

No patch file: nothing in s115/engine-qwen4 QSA selection
should change. Synthetic results only; no real-model or speed
claim.
