# Qwen4 tier C9 (s852): serving — prefix cache, batching, speculative (local legs)

Plan: `docs/qwen4-tier-c5-c10-plan.md` C9. This dir is the local /
synthetic part only: prefix-cache state snapshot/restore keyed and
bitwise, batching score/gen throughput shape synthetic, draft /
speculative acceptance measured synthetic BEFORE any real build
(n-gram draft + small draft model), minimal serving CLI/API surface
with named rejects, determinism. NO pod spend (pod leg parked, cap
is Jon's decision), shipped engine untouched, candidate
`engine-qwen4/` untouched — serving here is a synthetic hybrid trunk
(delta-net state + full-attn KV + MoE, scaled widths) proving the
mechanisms and gates the real candidate must pass. Synthetic
acceptance/throughput do NOT predict real Qwen4 numbers; they size
the mechanism and the measurement harness for the pod leg.

Real-model facts this design must respect (from C5–C8): state is
delta-net matrices (30 layers) + QSA KV (10 layers), f32 state
184320 B/token of KV at real widths (C7 sizing), MoE 256 experts
top-8+shared, greedy identity gate: batching/speculative/prefix-hit
must not change output ids vs single-stream greedy (plan C9 gate).
Draft options on real weights (Qwen3-0.6B dense, self-draft, MTP if
metadata exposes it) stay unmeasured until Jon approves a pod cap;
plan kill/park: real acceptance <40% or batching sync eats gains ->
park speculative, keep prefix cache only.

## Hypotheses

- H1 (prefix cache): snapshot/restore of hybrid state (delta-net S
  + attn KV + position), keyed by sha256(model_id || prefix token
  ids), longest-prefix hit + remainder prefill gives continuation
  logits bitwise identical to full prefill, every position. LRU
  eviction under a byte budget never changes results (miss =
  recompute). Named rejects: corrupt snapshot (checksum), model-id
  mismatch, snapshot larger than budget.
- H2 (batching): grouped expert matmat across sequences (weight
  rows outer, sequences inner, per-sequence accumulation order
  unchanged) gives per-sequence logits bitwise identical to
  single-stream for batch 1/2/4/8, in both score (prefill) and gen
  (decode), and a sequence's output is invariant to its batch
  mates. Throughput shape: expert weight bytes read per decode
  step fall from B*topk*expert_bytes (serial) toward
  unique_experts*expert_bytes (grouped); at real widths (256
  experts top-8) unique experts saturate slowly, so byte
  amortization at B=4-8 should be >=2x in the byte model.
  Synthetic wall-clock [VM EPYC-9D64 t1, contended] is
  direction-only; Python grouped loops may not beat serial wall
  time even when the byte model wins — that divergence itself is
  the finding to report, not hide.
- H3 (speculative verify): greedy speculative decoding with
  snapshot-rollback verify emits token ids exactly identical to
  target-only greedy on every synthetic corpus, for both drafts
  (n-gram prompt-lookup, small truncated draft model) and gamma
  2/4/8. Any mismatch is a hard fail, not a tolerance.
- H4 (acceptance, synthetic): n-gram draft acceptance is high
  (>=60%, plan's build threshold) on repetitive/phrase corpora and
  near zero on uniform-random; small-draft-model acceptance sits
  between, corpus-dependent. Expected tokens per target step and
  modelled net speedup (draft cost ratio stated, gross draft cost
  included per plan gate) follow acceptance; where acceptance
  <40% the modelled net speedup at gamma=4 is <1.1x, i.e. the
  plan kill line is the right shape. None of this predicts real
  Qwen4 acceptance — real draft quality is the pod-leg unknown.
- H5 (serving surface + determinism): minimal CLI/API validates
  requests with named rejects (unknown model, ctx overflow, batch
  too large, non-greedy sampling unsupported, max_tokens out of
  bounds, queue full/backpressure, prefix-cache model mismatch)
  and identical requests return byte-identical responses,
  including with prefix-cache hit vs miss and batch vs single.

## Hypotheses checked

(Filled after the runs; never edit Hypotheses above.)

## Parked (Jon)

Pod leg, no spend taken: real prefix-cache hit rate + latency
percentiles, aggregate tok/s vs ggml server same host [labelled],
real draft acceptance (Qwen3-0.6B / self-draft / MTP metadata
check) + net speedup gross of draft cost. Plan priced C9 pod
~$1.00-2.00; a single cpu3g-16-class session covering serving
bench + acceptance likely fits ~$0.60-1.20 at ~$0.64/hr if the
candidate binary + draft are staged in one image — Jon's cap
decision, not taken here.
