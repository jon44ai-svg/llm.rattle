# Prefill VNNI matmat integration design (s382, 2026-12-27)

How the `archive/perf-prefill4/` token-blocked VNNI matmat spike
(s368–s370, B=16 s380, quiet s381) would enter the engine
**if** Jon takes the s305 option-B foreign-C trust decision.
Design only: nothing integrated, no engine call exists, trust
decision not taken here, not bundled with promotion.

## Evidence being integrated

- Dot loop only (nibble unpack, scales, f32 epilogue excluded):
  quiet stream paired vs per-token `vnni512_1` [VM t1]:
  B=4 2.390, B=8 2.913, **B=16 3.175** [2.973..3.305];
  exact vs scalar oracle + full memcmp. Ceiling, not an
  engine prediction — unpack/epilogue pricing is gate 1 below.
- Dispatch regime split: prefill picks vnni512 blocked,
  decode picks vnni-256 (s133/s199/s369). Probe must
  distinguish AVX-VNNI (VEX, faults on this host) from
  AVX512-VNNI VL (EVEX).

## Boundary (same foreign TU as s337, one entry point added)

`vnni_prefill_matmat(handle, q8_acts, T, out_f32)` beside
`vnni_matvec` in the s337 ABI; handle/repack shared with
decode if layouts prove compatible (open question: decode
repack is 1.417× bytes s317 — prefill must not force a
second copy; if incompatible, prefill keeps portable path
until a unified layout is measured). Runtime checks:
rows/cols multiples, T range, finite scales; any failure →
portable path for that tensor/call, never fail the load.
Tails (s395, exact, canary-checked): greedy B16/B8/B4/B2/B1
decomposition, except remainder T%16 in {3,5,6,7} pads to the
next rung (dummy act rows, scratch+copy) — one weight pass
beats B2/B1 tail passes [VM t1 contended]; remainder 9–15
stays greedy (padded T=12 lost). Small T: threshold measured
s396, blocked from **T≥4** (`PF_PREFILL_BLOCKED_MIN_T` in
`archive/perf-prefill4/dispatch.h`, selector spec s397); T<4 stays
per-token/portable, T=2/3 likely wins but range-low rule not
met under contention — quiet rerun may lower to 2.

## Engine wiring

1. Prefill path only: multi-token matmat calls with
   T ≥ threshold route to `vnni_prefill_matmat` when a
   handle exists; decode (T=1) unchanged (s337).
2. Dispatch: measured per-machine autotune (s279 pattern),
   regime-split table (prefill ≠ decode pick), cached;
   `--vnni auto|off` covers both paths, `off` bit-identical.
3. Acts: Q8 quantization of the T×cols act block happens
   once in Rattle before the call; scales/epilogue either
   in-TU (priced, exactness-pinned) or Rattle-side —
   decide by the gate-1 measurement, not by preference.

## Gates before any default-on

1. Price the excluded parts: unpack + scales + epilogue
   included, quiet paired pp128 [VM t1], hypothesis first
   (rule 12); dot-loop 3.175× must survive as a stated
   fraction or the design stops here.
2. Exactness: pp128/gen128 gen_sha `6f9867799d6f`,
   QA 707/707 gen-id agreement, score byte-identical,
   sampler seeded IDs unchanged, `--vnni off` identical.
3. Speed: quiet paired prefill vs portable [VM t1], then
   same-session interleaved ggml pp ratio (the 52.8%
   baseline is the number to move; never cross-machine).
4. Memory: RSS before/after [VM t1]; no second repack copy
   without a measured budget.

## Gate-1 pricing update (s392–s394, 2026-12-27)

Priced in `archive/perf-prefill4/bench_epi.c` [VM t1 paired,
contended]: unpack is noise (0.4–0.6% of naive epi16,
~3% of lane16 if per-prefill, 0 with load-time repack).
Naive row-major epilogue is dead: epi16/dot16 time
6.4–8.5×, epi16 ≈ epi1 — hsum/scalar-S/M eats the
blocking gain. Lane=row form (this doc's s337 layout,
vector scales across 16 rows) is the viable kernel:
lane16 1.30–1.53× dot-only ceiling time, 5.86–5.89× vs
foreign per-token naive (denominator warning in
perf-prefill4 README; engine g unmeasured). Design
consequence: prefill **requires** the lane repack layout
shared with decode — no row-major fallback kernel.
Epilogue f32 not bitwise vs scalar form (3.66e-4 at
|out|~1e2); gate 2 must pin arithmetic order. Quiet
rerun + engine-side measurement still owed; nothing
integrated, trust still Jon's.
