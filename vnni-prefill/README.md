# vnni-prefill — production prefill VNNI matmat TU (s416)

Standalone foreign-C TU extracted from `perf-prefill4/` lane16
(s392–s397) behind the s382 boundary. Jo approved foreign-C
2026-12-28. UNPROVED: correctness rests on exactness gates.
Engine wiring is the decode lane's job; this dir ships the TU,
oracle tests, bench, and wiring notes only.

Layout is byte-identical to `perf-vnni-decode/` repack
(w[g16][block][gc64][lane16][4], sc/mn/d/dmin lane-transposed),
so one handle layout serves decode + prefill; no second copy.
Epilogue arithmetic order matches `vnni_decode.c`
(term = d*S − dmin*M, acc += ad*term; mul/sub/add, no FMA),
so each output column is bitwise the decode matvec result —
unlike the spike's FMA form (3.66e-4 diff, s393).

## Hypotheses

Written before any run in this dir (rule 12).

- H1 exactness: matmat bitwise vs per-token B=1 path and
  ≤1e-3 vs f64 oracle, types 4+6, T ∈ {1..17,31,32,33,63,
  64,65,127,128,129}, canary past out intact [VM t1].
  Why: integer S/M exact, epilogue order pinned to decode TU.
- H2 speed: T=128 stream (28× 2048×1024 tensors) paired
  vs per-token B=1 same TU ≥ 3.0× [VM t1]. Why: lane16 was
  5.86–5.89× vs foreign naive epi1 contended (s393); B=1
  here is the lane kernel itself, faster than epi1, so the
  ratio should land well under 5.9 but above dot-only
  B16/B1 direction (~3.2 quiet, s381).
- H3 tails: T=127 and T=129 paired vs B=1 ≥ 2.5×, and
  T=7 (padded rung) ≥ 1.5× [VM t1]. Why: s395 tail ratios
  held ≥2.9 dot-only; epilogue included here dilutes some.
- H4 sanitizers: ASan+UBSan test build clean, no reports
  [VM t1]. Why: all accesses bounded by checked shapes;
  padded dummy rows live in owned scratch.
- H5 size: shipped TU (vnni_prefill.c+.h) ≤ 300 lines.
  Why: spike kernel+dispatch extracts without harness.

## Run

    bash build.sh          # tests + bench, -O3
    bash build.sh asan     # ASan/UBSan tests only
    taskset -c 3 ./test_vnni_prefill
    taskset -c 3 ./bench_vnni_prefill

## Engine wiring notes (for decode lane)

- Route multi-token matmat with T ≥ `vnni_prefill_min_t()`
  (4, s396 rule) and a non-NULL handle to
  `vnni_prefill_matmat`; T<4 and any -1 return → portable.
  `--vnni off` must stay bit-identical (never call).
- Acts: Q8-quantize T×cols once Rattle-side; pass
  qs[T][cols] int8 + ad[T][blocks] f32. bsums are computed
  in-TU per token (cheap vs dot; spike precomputed them).
- Out is out[rows][T] row-major (spike layout). If engine
  wants [T][rows], transpose in Rattle or add a strided
  variant later — measure before adding ABI.
- Create-time source format = decode TU's (u, sc stride
  16/block, mn stride 8/block Q4 only, d/dmin). If decode
  lane unifies handles, this TU's struct can merge into
  VnniMat unchanged; keep one repack copy (1.417× bytes).
- Build: compile TU with `-ffp-contract=off` (FMA contraction breaks bitwise-vs-decode, H1).
- Dispatch: supported() probes AVX512F/BW/VL/VNNI (EVEX
  zmm). No VEX rung: prefill pick is 512-blocked (s369);
  hosts without it fall back portable. Autotune may still
  override per-machine (s279).
- Gates before default-on (s382): gen_sha pin, QA 707/707,
  score byte-identical, quiet paired pp128, RSS check.

## Hypotheses checked

Runs: run1.txt, run2.txt [VM t1], loadavg1 ~3.2 sibling-
contended, paired same-round ratios are the claim; absolutes
direction-only. Per-token denominator = T calls of this TU's
B=1 lane kernel + column scatter (stronger than spike epi1).

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | bitwise vs B=1, oracle ≤1e-3, canary | ALL PASS types 4+6, 23 T values, oracle max 5.28e-4; needs `-ffp-contract=off` (default FMA contraction broke bitwise in B>1 rungs) | held, with build-flag condition |
| H2 | T=128 paired ≥3.0× vs per-token | 2.229 / 2.202 [ranges ~2.18–2.33] | **failed** — B=1 lane denominator is far stronger than spike epi1; blocked kernel itself 67.7–69.0 Gelem/s stream |
| H3 | T=127/129 ≥2.5×, T=7 ≥1.5× | 2.030/1.974, 1.982/1.946, T=7 1.890/1.942 | **failed** at 127/129 (tail cost + strong denominator), held T=7 padded |
| H4 | ASan/UBSan clean | ALL PASS, no reports | held |
| H5 | shipped TU ≤300 lines | 250 + 42 = 292 | held |

What it changes: TU is exact/safe and ~2.2× its own per-token
lane form at T=128 [VM t1 contended]; engine pp gain g vs
portable matmat remains unmeasured (s382 gate 3) — do not
quote 2.2× as engine gain. Wiring must compile this TU with
`-ffp-contract=off` or bitwise-vs-decode is lost.
