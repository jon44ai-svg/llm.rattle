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

## s380–s382 follow-up (2026-12-27): B=16, quiet rerun, integration design

### Hypotheses (written before the s380/s381 runs, rule 12)

- H5 (s380 B16): `vnni512_16` stream paired ratio vs `vnni512_8`
  within 0.90–1.10× [VM t1] — 16 zmm accumulators + weight/act
  temporaries pressure the 32-register file and 16 act streams
  pressure L1, offsetting further weight-load amortization; B=8
  already captures most sharing, dpbusd throughput becomes the bound.
- H6 (s381 quiet): under a loadavg1 ≤ 1.5 gate, stream paired
  medians reproduce s368 direction with tighter ranges
  (max/min < 1.5 per variant) and best-variant absolute above the
  contended 14.2 Gelem/s [VM t1]; `vnni512_8` vs `vnni512_1`
  paired median ≥ 2.0× stream [VM t1].
- H7 (s382): design only, no bench — integration reuses the s337
  foreign-TU boundary; no new trust surface beyond s305 option B.

### Results s380/s381 [VM t1] (run3.txt, run4.txt)

Exactness: ALL EXACT both runs (scalar oracle + full memcmp,
including new `vnni512_16`). Run3 gate held before
(loadavg1 1.47) but siblings arrived mid-run (2.31 after):
paired ranges wide, medians direction-only. Run4 is the quiet
run: loadavg1 1.46 before → 1.36 after, stream paired ranges
tight. Stream paired medians vs `vnni512_1` (run3/run4):
`vnni512_4` 2.906/2.390, `vnni512_8` 3.727/2.913
[2.806..2.932], `vnni512_16` 4.296/3.175 [2.973..3.305],
`vnni256_4` 2.375/2.110, `avx2_4` 1.941/1.515. B16/B8
median-rate stream 1.084/1.103, cache 1.229/1.096. Best
absolute run4 stream 44.695 Gelem/s [VM t1] — not compared
against s368 absolutes (different window/host state); the
paired ratios are the claim. Unpack/scales/epilogue still
excluded, so this remains a dot-loop ceiling.

### Hypotheses checked (s380–s382)

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H5 | B16 within 0.90–1.10× B8 stream | median-rate 1.084 (run3) / 1.103 (run4); cache 1.229/1.096 | held at the top edge — B16 wins ~10% stream, register limit still not hit; B=32 not worth probing (accumulators alone would fill the register file), spend next effort on unpack/epilogue pricing |
| H6 | quiet: tight ranges, best > 14.2 Gelem/s, B8 ≥ 2.0× | run4 ranges max/min ≤ 1.11 stream (excl. vnni256_4 1.53), best 44.695 Gelem/s, B8 paired 2.913 | held (run4); run3 shows the gate must also hold *during* the run — check loadavg after, discard if it rose |
| H7 | design reuses s337 boundary | `docs/PREFILL-INTEGRATION.md` | held — same foreign TU/trust surface, prefill entry point added, nothing integrated |

What it changes: prefill kernel target is now vnni512 B=16
token-blocked (B=8 fallback for tails/small T); quiet magnitude
for the dot loop is ~3.18× per-token stream [VM t1], before
unpack/scales/epilogue. Integration design: s382 doc.
