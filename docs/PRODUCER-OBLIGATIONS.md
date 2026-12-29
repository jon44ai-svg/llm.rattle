# Producer obligations — discharge plan (s197, 2026-12-27)

Consolidates the open obligations from `proof-q8quant/` (s174),
`proof-repack/` (s173), `proof-softmax/` (s176), and the RMSNorm
proof (s175; jewel worktree unreachable, re-derived and merged
s705 as `proof-rmsnorm/PROOF.md`, paper proof + harness, not
machine-checked). Nothing below is machine-checked
today; the proved crates *assume* several of these. Rule: **assert
first (cheap, loud), prove second (extract crate), never weaken an
existing proof to close a gap.**

**Update s270 (2026-12-27):** P0 guards implemented (s208,
`archive/engine-v18-guards/`, 13/13 guard cases, gen_sha bit-identical)
and carried into the final candidate
`archive/engine-v19-full-combine-strict/` (s255; guards 13/13 +
`--temp nan` rejects, transforms 27/27). Producer memcmp gate
`tools/check_producers.py` (s233) is in CI. Larger KV-f16 ppl
corpus done (s204, 2,605 tokens, no measurable degradation).
Still owed: `kv16_load` inf/NaN finiteness, machine-check
extraction (f32 lemmas → quantize/repack crates), residual
magnitude invariant. Promotion of s255 is Jon's call, gated on
quiet paired re-bench both `--kv` modes (4 honest no-runs).

Priority: P0 = silent wrong-answer/overflow reachable in principle;
P1 = blocks a machine-checked claim; P2 = completeness.

## P0 — runtime asserts (done s208, in s255 candidate)

| # | Obligation | Site | Assert / guard | Why |
|---|---|---|---|---|
| 1 | Activations finite, amax = 0 or ≥ 2^-121 (hypothesis H) | every `quantize_input` call (RMSNorm/SwiGLU outputs) | debug+release check `amax` finite and not tiny-subnormal; NaN/inf upstream currently voids AllQ8 silently, q unspecified | s174 §5.1; q=−128 → Q6 i16 overflow 32768 (s173 gap 4) |
| 2 | Softmax denom > 0 and not NaN | attention softmax, once per head | `assert denom > 0 && denom == denom`, or init `mx = scores[0]` instead of −1e6 sentinel | all-`−inf`/`+inf`/NaN/sentinel-underflow silently NaN all outputs; s45 reference rejects (s176 §5) |
| 3 | RMSNorm `ss` finite | 5 norm sites in shipped residue | assert `ss` finite once per norm | **DISCHARGED by assert (verified s705)**: `guard_finite(ss)` at rmsnorm_into/head_norm_fast/qk_norm_rope_kv x2/rmsnorm_quant_fused, needle-pinned 5/5 in proof-rmsnorm harness; ss overflow fails loud, no silent zero (PROOF.md §4) |
| 4 | Stale `acts` never consumed | `quantize_input` `cols % 256 != 0` no-op fallback | caller assert / poison-fill in debug | fallback leaves stale Q8K blocks indistinguishable from fresh (s174 §5.3) |
| 5 | Sampler `temp` sane | sampler entry | reject NaN temp (tiny→one-hot, inf→uniform are defined) | NaN temp → NaN output silently (s176 §5) |

Cost: one branch per block/head/norm — below bench noise; verify with
gen_sha `6f9867799d6f` unchanged + Paris.

## P1 — per-producer ensures (bit-identity or re-prove)

Every producer of Q8K blocks must either be bit-identical to
`quantize_block` (transfers s174 Thms 1–4 wholesale) or carry its own
AllQ8/BsumsOf proof — especially the missing lower clamp
(`nearest_int(-127.5) = -128`):

| Producer | Route | Status |
|---|---|---|
| `quantize_block` (scalar) | paper-proved under H; extract to crate for machine check | s174 |
| SIMD quantizer (s183) | micro memcmp bit-identical incl. ties/zero — keep as regression gate | done, gate in CI |
| Fused SwiGLU+quantize (s147) | memcmp gate exists; do-not-ship anyway | done |
| Fused RMSNorm+quantize, prefill repack quantize | memcmp-vs-scalar gate `tools/check_producers.py` (s233): actual v17 code extracted, fused vs `rmsnorm_into`+`quantize_row` and repack vs per-token `quantize_block`+transpose, d-bits/qs/bsums + y bits + tail lanes, ties/zero/fallback cases; negative-tested (tampered producer traps) | done, gate in CI unproved job |
| KV-f16 / KV-Q8 writers (s149/s150) | not Q8K, but same pattern: finiteness assert on K/V (`kv16_load` drops inf/NaN) | owed, flag-gated |

## P1 — machine-check extraction (in dependency order)

1. **f32 spec lemmas** (novel work, upstream-shaped): `nearest_int`
   rounding + `to_bits` mantissa, f32 div/mul rounding, exp
   monotonicity A2 (not implied by Near32; grid-tested only).
   Blocks s174 (b)(c) and s176 order preservation.
2. **quantize crate**: `quantize_block` extracted q4k-block-style,
   ensures AllQ8×BsumsOf under requires H. Mechanical once (1) lands:
   max-loop invariant, array assembly, cast no-ops.
3. **repack crate**: converter+kernel L1–L4; needs Simd<T,32> lane
   spec (or asm-style reference body), Vec/index injectivity lemmas,
   shape guards as requires, write-order invariant (parallel
   converter invalidates L1(c) — re-prove if load parallelizes).
4. **softmax/rmsnorm standalone kernels** + engine refactor to call
   them (inlined sites aren't covered by a proved standalone kernel);
   needs f32-slice spec harness (proved crates are integer-only).
5. **Residual-stream magnitude invariant**: the only route to
   discharging RMSNorm ss-finiteness and quantizer H by proof rather
   than assert; nobody states it today. Until then P0 asserts are the
   honest discharge.

## P2 — completeness

- Float epilogue excluded from repack S/M: d/dmin f16→f32, meta-lane
  placement, f32 accumulation order (bit-identical claim unproved).
- GGUF metadata validation discharging `eps > 0`, shape guards
  (`rows%64/32`, `cols%256`) at load instead of per-kernel requires.
- Aliasing contracts: `rmsnorm_into` non-aliasing is comment-only;
  `head_norm_fast` in-place ordering needs a stated invariant.
- Larger ppl corpus for KV-f16: done s204 (8 texts, 2,605 scored
  tokens; v17 ppl 30.3212 vs KV-f16 29.9003, not an improvement claim).

## Sequencing

P0 asserts (one engine PR, gen_sha-gated) → memcmp gates for any new
producer (standing rule) → f32 lemmas upstream ask (add to
`docs/UPSTREAM-ASKS.md`) → quantize crate → repack crate →
softmax/rmsnorm kernels. Each step keeps the paper proofs as the
statement of record; a step is done only when the prover or the
assert actually runs in CI.
