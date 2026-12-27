# perf-attention — decode KV: online-softmax single pass (s148) + GQA KV-share (s151)

Repo-only Python reference oracle (pure stdlib, float64) + design. No Rattle
engine edits here; VM implementation/bench is a handoff to Quill/coordinator.
`attn_ref.py` is the reference, `test_attn.py` pins the algebra, load model,
and traffic model.

## Baseline (engine-v3 decode attention)

Per layer, per q head j (kv = j // group, group = nq/nkv = 2 for Qwen3-0.6B):

1. scores[s] = dot(q_j, K_kv[s]) * scale for s = 0..pos (K rows read once)
2. softmax: max-subtract, exp, sequential denom, probs[s] = exp/denom
3. out_j[i] = sum_s probs[s] * V_kv[s][i] (V rows read once)

`scores[]` and `probs[]` are O(ctx) per head; K/V rows are loaded once per
q head (so each KV head is loaded group=2 times).

## s148 — block online softmax, single pass over KV

Per head: running `m = -inf`, denominator `l = 0`, accumulator `acc[d] = 0`.
For each block of `B` positions (default B=16, matching the 16-lane SIMD
width; tails shorter):

1. compute block scores with the same dot order;
2. `m_new = max(m, block_scores)`; if `m_new > m` (strict):
   `alpha = 0 if m == -inf else exp(m - m_new)`; `l *= alpha`;
   `acc[i] *= alpha` for all i; `m = m_new`;
   count one rescale event: `d + 1` flops;
3. for each score in block order: `w = exp(score - m)`; `l += w`;
4. accumulate `acc[i] += w * V_s[i]` in block/position order.

Finally `out = acc / l`.

Eliminates the O(ctx) scores/probs arrays and the second loop. K and V rows
are still each read once per head (same K/V bytes), but no O(ctx) buffer is
written or re-read; scratch is O(B). Rescale cost is bounded: at most one
rescale per block per head => `ceil(ctx/B)` events worst case (monotonic
scores), `~H_(ctx/B)` for random scores. At ctx128, B=16: worst 8*(129)=1032
rescale flops vs ~32768 mult-adds per head (~3% worst; ~0.3% expected).
Edge cases covered in tests: ctx=1, block > ctx, non-multiple tail, equal
scores (uniform), large score scale (1e4, max-subtract stable), monotonic
scores (rescale count exact).

## s151 — GQA: share KV loads across the head group

Loop order becomes: kv head outer, block middle, group heads inner.

- Load K block once (nb rows) and compute scores for every q head in
  `[kv*group, (kv+1)*group)` (contiguous `j // group` mapping, same as
  engine-v3).
- Load each V row once and accumulate it into the group heads' accumulators.

Per-head arithmetic is kept identical to s148 per-head (same dot order,
same rescale, same weight order, same V accumulate order), so in Python
float64 the shared and per-head outputs are **bit-identical** (tested with
`assertEqual`). Only loads are shared: K/V row loads drop from `nq*ctx` to
`nkv*ctx` per layer -> **2x fewer** for Qwen3-0.6B (16->8 heads), `group`x
in general. Arithmetic (dots, exps) is unchanged; only memory traffic and
loop layout change.

## Arithmetic order (for the Rattle port)

- dot: sequential `i = 0..d-1` multiply-add; then `* scale`.
- max: strict `>` folding; equal scores keep the current max (no rescale).
- weights: `exp(score - m)` in ascending position order.
- denom/acc: sequential position order; V accumulate outer `s`, inner `i`.
- `out[i] = acc[i] / l`.
- f32 note: online rescaling reorders float sums vs the naive two-pass, so
  Rattle f32 outputs differ in low bits; validate with max_abs/rel-L2 on
  fixed vectors and greedy-id hash on the real model, keeping the existing
  exact-order path available as a flag (engine-v3 already has `'e'`).

## Traffic model (analytic, per decode token, all layers)

`traffic_model()`: K/V bytes read = `layers * heads_loaded * ctx * 2(K,V) *
d * elem_bytes`; KV cache storage per token = `layers * 2 * nkv * d *
elem_bytes` (independent of sharing); scratch peak = live score/weight
floats x 4 B: naive `2*ctx`, online `2*B`, shared `2*group*B`.

Qwen3-0.6B: layers=28, nq=16, nkv=8, d=128; quant weights per token
390,491,136 B = 372.4 MiB (perf-repack: 1,490,944 Q4_K blocks x 144 B +
837,120 Q6_K blocks x 210 B).

K+V MiB read per decode token:

| ctx | naive f32 | shared f32 | naive f16 | shared f16 |
|---:|---:|---:|---:|---:|
| 16 | 7.0 | 3.5 | 3.5 | 1.75 |
| 64 | 28.0 | 14.0 | 14.0 | 7.0 |
| 128 | 56.0 | 28.0 | 28.0 | 14.0 |
| 256 | 112.0 | 56.0 | 56.0 | 28.0 |
| 512 | 224.0 | 112.0 | 112.0 | 56.0 |
| 1024 | 448.0 | 224.0 | 224.0 | 112.0 |
| 2048 | 896.0 | 448.0 | 448.0 | 224.0 |

As a share of 372.4 MiB weight traffic per token: ctx128 naive f32 15.0%,
shared f32 7.5%, shared f16 3.8%; ctx512: 60.1% / 30.1% / 15.0%; ctx1024:
120.3% / 60.1% / 30.1%. At long context attention KV traffic overtakes the
whole weight stream, so sharing/f16 target the biggest remaining gap.

KV cache storage per token: **224 KiB f32** (112 KiB f16); at ctx1024 that
is 224 MiB f32 / 112 MiB f16. Scratch peak per head pass: ctx128 B=16 naive
1024 B vs online 128 B vs shared 256 B (for the 2-head group).

Note: f16 KV (s149) is a separate task, not done here; it multiplies with
s151 (shared f16 = 14 MiB at ctx128) but needs its own quality gate.

## Integration plan for engine-v3/v4 Rattle (VM handoff)

1. Implement s151 first (zero precision change, exact per-head order):
   new decode-attention kernel outside `attn_decode_simd` or replacing it,
   kv-head outer / block inner / group heads inner; K block loaded once
   (16 lanes = one Simd<f32,16> per K vector chunk), V block loaded once
   into 8 x 16-lane registers and multiplied into each head's accumulators.
2. Add s148 block online softmax (B=16) to that kernel: drop scores/probs
   scratch; rescale acc/denom only on new max; keep max-subtract exp.
3. Keep the existing exact-order path selectable (current `'e'` flag) and
   default greedy behaviour safe: verify pp128/gen128 generated-id sha vs
   engine-v3 and QA 5/5; report any id change honestly (f32 reorder).
4. Bench [VM t1] with taskset -c 0, same model sha ac2d9771..., interleaved
   with engine-v3 and ggml same-window; record decode tok/s at ctx128/512
   and attention-only cycles if separable. Label machine+threads.

## Gate and evidence

```
python3 -m unittest discover -s perf-attention -p 'test_*.py' -v
```

- [GH Actions] run 52027037009 (workflow_dispatch of branch; python job,
  Python 3.12, 2026-12-26T23:47Z): **success** — `attention oracle tests
  (s148/s151)` step success, **Ran 9 tests in 0.231s, OK**. All existing
  python-gate steps green.
- Proposed `ci.yml` python-job line for coordinator (`.github` stays
  coordinator-owned tonight):
  `- run: python3 -m unittest discover -s perf-attention -p 'test_*.py' -v`

Tests cover: Qwen3 shape block variants {1,4,16,32} vs naive (max_abs <
1e-12); ctx=1/tails/block>ctx; equal scores -> mean(V); scale 1e4
stability; shared == online bit-identical (Qwen3 + groups 1/3/4); load
counts nq*ctx -> nkv*ctx (2x/group-x); scratch peaks; monotonic rescale
counts per block (12, 3, 1 per head); exact traffic numbers and validation.

## Files

- `attn_ref.py` — `attn_decode_naive`, `attn_decode_online` (s148),
  `attn_decode_gqa_shared` (s151), `traffic_model`/`Traffic`,
  `make_inputs`, `max_abs_diff`, `output_checksum`, `golden_lines`,
  `main()` (traffic table).
- `test_attn.py` — tests (`golden_lines()` checksum vectors for Rattle diff).

Non-goals: no Rattle/VM measurements here, no fabricated speedups; the
traffic numbers are an analytic model and exact-tested.
