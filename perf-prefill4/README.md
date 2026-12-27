# perf-prefill4 — VNNI token-blocked prefill matmat spike (s368–s370, 2026-12-27)

Unproved foreign-C microbench, **not integrated** (foreign-C trust is
Jon's decision, s305/s317/s329). Shape = attn_q-like matmat:
rows=2048, cols=1024, T=128 tokens; unpacked Q4 values `u` in 0..15,
Q8 activations `q` in -127..127. Nibble unpack, scales and f32
epilogue excluded — this isolates the dot loop + weight-load sharing,
so Gelem/s is a ceiling for the dot portion, not an engine prediction.
Two regimes: **cache** (one 2 MiB tensor repeated, L3-resident) and
**stream** (28 distinct tensors, 56 MiB, processed tensor-by-tensor as
an engine layer would). Variants interleaved round-robin, median +
paired ratio vs `vnni512_1` in the same round. Exactness: every
variant vs scalar oracle on rows {0,1,2047} × all T, plus full-output
memcmp vs `vnni512_1`.

Run: `bash build.sh && taskset -c 3 ./bench`

## Hypotheses

Written before the run (rule 12).

- H1 (s368): `vnni512_4` (4 tokens share each weight load) paired
  ratio vs `vnni512_1` ≥ 1.15× cache [VM t1] — weight load + loop
  overhead amortizes over 4 dpbusd chains.
- H2 (s368): `vnni512_8` within ±5% of `vnni512_4` cache [VM t1] —
  8 accumulators + 8 act streams hit register/L1 limits.
- H3 (s369 dispatch): stream regime flips the decode dispatch result:
  `vnni512_4` ≥ 1.05× `vnni256_4` paired [VM t1], because prefill
  reuses each weight byte T=128 times from L3, so the 512-bit
  streaming penalty seen in decode (s133: ~0.47×) should not apply.
- H4 (s370 roofline): best stream variant's implied weight-stream
  rate (Gelem/s ÷ T, one weight byte per T elems) stays below the
  s118 DRAM triad 38.10 GB/s [VM t1] — prefill matmat is
  compute/instruction-bound, not DRAM-bound, at T=128.

## Results [VM t1] (run1.txt, run2.txt; loadavg 2.9–3.5, sibling workers)

Exactness: ALL EXACT both runs (scalar oracle + full memcmp).
Absolutes are quota-crushed and **unquotable** (best 14.2 Gelem/s
stream vs 24–33 Gelem/s best in perf-prefill3's quieter windows);
only paired same-round ratios are claimed, and cache-regime paired
ranges straddle 1.0 under quota bursts, so cache verdicts are
median-direction only. Stream paired medians (run1/run2) vs
`vnni512_1`: `vnni512_4` 2.54/2.15, `vnni512_8` 3.25/2.51,
`vnni256_4` 2.29/1.81, `avx2_4` 1.65/1.38, `vnni256_1` 0.82/0.67.
Note: this VM host exposes `avx512_vnni` but not `avx_vnni`
(s133's host had both), so the 256-bit rung is EVEX VL form;
VEX-encoded vpdpbusd faults here — dispatch must probe the exact
encoding, not just "VNNI present".

## Hypotheses checked

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | vnni512_4 ≥1.15× vnni512_1 cache | cache paired median 2.47/2.21 (ranges straddle 1); stream 2.54/2.15 | held (stream); cache direction-only under contention |
| H2 | vnni512_8 within ±5% of _4 cache | stream _8/_4 median ratio 1.25/1.25; cache 1.36/1.03 | **failed** — 8-token blocking wins stream; register limit not hit at B=8 |
| H3 | stream vnni512_4 ≥1.05× vnni256_4 | median-rate ratio 1.07/1.18 stream | held — prefill dispatch ≠ decode dispatch; 512 rung wins when weights are L3-reused |
| H4 | best stream weight rate < 38.10 GB/s triad | 14.2 Gelem/s ÷ 128 = 0.11 GB/s weight bytes | held trivially; real bound is L3 weight re-read (per-token 256 MiB/tensor vs blocked-8 32 MiB) + act loads + hsum, not DRAM |

## What it changes

- s368: next prefill kernel should token-block B=8 (try B=16) in
  the VNNI form; per-token weight re-streaming is the dominant
  avoidable traffic. Quiet rerun owed before any magnitude claim,
  and unpack/scales/epilogue must be priced in (excluded here).
- s369: dispatch table needs a regime split — decode picks
  vnni-256 (s133/s199), prefill picks vnni512 blocked; probe must
  distinguish AVX-VNNI (VEX) from AVX512-VNNI VL (EVEX).
- s370: prefill roofline at T=128 is instruction/L3-bound, not
  DRAM-bound; DRAM only re-enters via the 1.417× repack layout
  question (s317) at small T. Nothing integrated; foreign-C trust
  still Jon's call.
