# `--kv auto` threshold design (s301, 2026-12-27)

Design only — not implemented, threshold is Jon's policy call
(s228). Today: `--kv f32` default bit-identical v17,
`--kv f16` opt-in exact s149 numerics, only selected cache
allocated.

## Identity: KV bytes vs ctx (Qwen3-0.6B, exact arithmetic)

28 layers × 8 KV heads × d128 × 2 (K+V): f32 229,376 B/token,
f16 114,688 B/token. KV is prompt-sized (`cap = prompt + gen`),
not `context_length`-sized, so `cap` is the decision input.

| cap (tokens) | KV f32 MiB | KV f16 MiB | saved MiB |
|---:|---:|---:|---:|
| 512 | 112 | 56 | 56 |
| 1024 | 224 | 112 | 112 |
| 2048 | 448 | 224 | 224 |
| 4096 | 896 | 448 | 448 |
| 8192 | 1792 | 896 | 896 |
| 16384 | 3584 | 1792 | 1792 |
| 32768 | 7168 | 3584 | 3584 |

RSS check: measured delta f16−f32 −229 MB at ctx2048 and
−459 MB at ctx4096 [VM t1] (s231), matching the table
(224/448 MiB) — identity holds, no hidden second cache.
Weights (repacked 457,668,608 B ≈ 436 MiB) dominate below
ctx2048; KV dominates above ctx4096.

## Evidence bearing on T

- Quality: f16 ppl corpus delta −0.0140 NLL at 2,605 tokens
  (s204, not an improvement claim), QA parity band (s223).
  No ctx-dependent quality cliff measured; long-ctx quality
  beyond corpus length is unmeasured either mode.
- Speed short ctx: quiet paired combinef16 decode 0.991
  [0.942,1.024] [VM t1] (s272) — neutrality, ranges straddle 1.
- Speed long ctx: direction positive ctx4096 (s231 partial,
  contended, magnitude unproven); AB/BA rerun still owed.
  Memory halving is exact regardless of speed verdict.
- Numerics change is the real cost: f16 ids diverge from f32
  (gen idx17 pp128). Auto must never surprise: banner prints
  resolved mode, explicit `--kv` always wins.

## Options for Jon

A. **No auto** (status quo): f32 default, f16 opt-in. Zero
   surprise; long-ctx users must know the flag.
B. **Fixed T**: `--kv auto` resolves f16 iff `cap >= T`,
   default stays f32 unless Jon also flips default to auto.
   Candidate T values: 4096 (saves 448 MiB, KV≈2× weights),
   8192 (saves 896 MiB, conservative), 2048 (aggressive,
   s149 prefill direction, magnitude untrusted).
C. **Memory-budget auto**: f16 iff projected f32 KV exceeds
   a byte budget (e.g. 512 MiB ⇒ T≈2340) or a fraction of
   available RAM. More principled across models (bytes/token
   is metadata-derived), but RAM probing is new surface and
   makes runs machine-dependent — bad for bench identity.
   Prefer B with T stated in tokens for this model class;
   revisit C if larger Qwen shapes land (s105–s115 gated).

Recommendation: B, opt-in `--kv auto` first with T=4096,
default unchanged; flip default to auto only after long-ctx
AB/BA speed + a long-ctx quality spot check. T=4096 is where
f32 KV (896 MiB) exceeds repacked weights 2× and this VM's
memory pressure already blocked ctx4096 benches (s273/s290).

## Implementation sketch (when Jon picks)

Parse `auto` beside f32/f16; resolve once after
`cap = prompt.len() + gen_count` (score: text length) and
before allocation; no mid-run conversion (s228 rationale).
Banner: `kv=f16 kv_auto=cap4096>=T4096 kv_bytes_token=114688`
(resolved mode first, so existing parsers keep working).
Bad value error becomes `(f32|f16|auto)`.

Gate: same prompt auto below T gen_sha == f32 pin
(`6f9867799d6f` pp128 shape), auto at/above T == f16 pin
(`4a9dee8c4031`); boundary cap=T−1/T/T+1 banner + RSS delta
matches table; explicit f32/f16 unchanged; transforms
regenerated, notebook rule-11 if promoted.
