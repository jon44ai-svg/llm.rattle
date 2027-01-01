# i16-bounds-proved — i16 intermediate bounds (s628, absorbs s588)

Smallest standalone proved crate for the i16 bounds the Q4/Q6
maddubs contracts rely on implicitly (plan P7-15), in the exact
`AllU4`/`AllU6`/`AllQ8`/`Within` vocabulary of `q4k-block` /
`q6k-block`, so consumers need no translation lemma. Scalar Rattle
only: no asm, no engine hot-path change, no promotion. Each fn
returns `i16`, so the cast itself is the checked claim: ensures
state exact equality to the spec integer sum plus its tight
`Within` bound.

| fn | bound | derivation | tight witness |
|---|---|---|---|
| `pair_q4` | 3810 | maddubs pair, 2·15·127 | u=15,15 q=127,127 |
| `pair_q6` | 16002 | maddubs pair, 2·63·127 | u=63,63 q=127,127 |
| `bsum16` | 2032 | Q8_K bsum, 16·127 | q=127×16 |
| `acc_q4_16` | 30480 | Q4 split-16 i16 acc, 16·15·127 | u=15 q=127 ×16 |
| `acc_q6c_8` | 32512 | Q6 centered split-8 i16 acc, 8·32·127 | u=0 q=−127 ×8 |

Fences (why the splits / `AllQ8` are load-bearing, oracle-checked):
unsplit Q4 32-wide acc reaches 32·15·127 = 60960 > 32767 (s181
wrap); Q6 centered with q=−128 reaches 8·32·128 = 32768 > 32767
(s588/s173 gap 4) — `AllQ8` (q ≥ −127) is exactly what keeps
`acc_q6c_8` inside i16. Pair bounds are the `vpmaddubsw`
no-saturation stage: 3810 / 16002 ≪ 32767 under `AllU4`/`AllU6` ×
`AllQ8`.

## Hypotheses

- H1: oracle exact [VM host t1]: `oracle.py --selftest` passes
  (tight witnesses, both fences, saturating-i16 model agreement on
  deterministic extremes) and `--check` matches the harness lines.
- H2: proved bazel build of `//examples/i16-bounds-proved:i16_bounds_proved`
  passes in the dispatch proved CI job [GH Actions] at the pinned
  compiler with no weakened contracts/axioms; risk is Antt proof
  drift in the new entries (copied shapes from q4k-block), not the
  arithmetic — every bound above is attained, so none can shrink.
- H3: existing proved crates' contracts unchanged (this crate is
  additive; CI staging list + `tools/check_proved_ci.py` only).

## Hypotheses checked

- H1: HELD [VM EPYC-9D25 t1]: `oracle.py --selftest` + `--check` pass
  (bounds tight, fences 60960/32768 overflow, saturation identity
  under AllU4/AllU6 × AllQ8, exhaustive pair term ranges).
- H2: PENDING coordinator CI dispatch (proved job is
  dispatch/schedule-only; not run locally, no compiler download).
  Row stays `doing` until that dispatch is green.
- H3: HELD: diff is additive (new crate + CI staging/target/run +
  check_proved_ci list); no existing crate contract touched.
