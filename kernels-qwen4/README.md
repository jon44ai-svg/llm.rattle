# kernels-qwen4 — Q8_0 / BF16 / IQ4_NL kernels for qwen4exp (s724, wave 1)

Jon authorized Qwen4 MoE implementation 2026-12-31. This lane covers
the `kernel_missing=(BF16,IQ4_NL,Q8_0)` set from s681 for real
qwen4exp: Q8_0 token_embd/output + non-expert matvecs (304 tensors),
BF16 HC/indexer/ssm_beta_alpha (133 tensors), IQ4_NL PLE table
[128, 160003584] (1 tensor, 11.52 GB — gather rows of width 128,
never dequantize the whole table). Synthetic blocks only, no
downloads; shipped engine-v20-residue untouched. Exactness is the
gate; bench is indicative (other lanes run in parallel on this VM).

## Formats (read from ~/workspace/llama.cpp ggml headers, not guessed)

- Q8_0, ggml type 8 (`ggml.h`), `block_q8_0` (`ggml-common.h`):
  34 B / 32 elem — f16 `d` @0, int8 `qs[32]` @2. Dequant
  `y_i = d * qs_i` (`dequantize_row_q8_0`, ggml-quants.c).
- IQ4_NL, ggml type 20, `block_iq4_nl`: 18 B / 32 elem — f16 `d`
  @0, uint8 `qs[16]` nibbles @2. Codebook `kvalues_iq4nl` =
  [-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113].
  Nibble order (`dequantize_row_iq4_nl`): low nibble of `qs[j]`
  -> element j, high nibble -> element j+16, j in 0..15.
  `y = d * kvalues_iq4nl[nibble]`. PLE row width 128 = 4 blocks,
  72 B/row packed; 160003584/128 = 1,250,028 rows.
- BF16, ggml type 30: plain bf16, 2 B/elem, dequant is the exact
  bit shift `f32_bits = u16 << 16`.

## Reused vs new

Reused (copied/adapted with attribution in source comments):
- s438 `archive/kernels-q8/q8.c`: f16->f32 decoder, Q8_0 dequant,
  scalar f32 matvec, per-32 activation quantization, integer q8
  matvec (scalar + AVX2 sign-trick `vpmaddubsw`, bitwise-equal
  paths), type/shape rejection shape.
- s440 `archive/perf-q8_0-matmat` verdict: prefill matmat form is
  AVX2 widen (`pmovsx` + `pmaddwd`), token-block B=4, full int8
  range incl. qs=-128 (maddubs carries a -128 hole, only ~5%
  faster there). s440 measured SoA codes + pre-decoded scales;
  here the widen form is adapted to raw AoS 34 B blocks (loader
  SoA repack is a later lane), so its 13.2-13.5 Gelem/s [VM t1,
  EPYC, cache, T=128] is a reference, not a promise.

New here: Q8_0 matmat on AoS blocks, BF16 dequant + matvec
(scalar + AVX2), IQ4_NL row dequant + bounds-checked row gather,
unified named-error dispatch across the three types, f64 Python
oracle + standalone `check.py`, labelled bench.

## Design

- `kq4.h`/`kq4.c` — kernels. Raw AoS packed rows in, f32 out.
  Named errors, no silent fallback: `KQ4_ERR_NULL`,
  `KQ4_ERR_TYPE` (unknown ggml type id), `KQ4_ERR_UNSUPPORTED`
  (known type, no such op — IQ4_NL matvec), `KQ4_ERR_SHAPE`
  (cols not a positive multiple of block size / bad dims),
  `KQ4_ERR_INDEX` (gather row out of range; all indices validated
  before any write, so a rejected gather writes nothing).
- Q8_0 matvec: f32 scalar path + integer q8 path (activations
  quantized per 32 to [-127,127], exact int32 block dot S,
  epilogue `acc += (d_w*d_a)*(float)S` in block order).
- Q8_0 matmat (prefill): Y[T][rows] from pre-quantized
  activations q[T][cols]/d_a[T][nb]; AVX2 widen_b4 shares each
  weight-block widen across 4 tokens; per-(token,row) epilogue
  order identical to matvec_q8, so outputs must match matvec
  bitwise. Scalar matmat = per-token matvec (reference).
- BF16 matvec: scalar sequential; AVX2 widens 8 bf16->f32
  (`cvtepu16` + `slli 16`), mul+add (no FMA: `-ffp-contract=off`
  exactness build), 8-lane accumulator, fixed-order hsum.
  Summation order differs from scalar — tolerance vs oracle,
  not bitwise between paths.
- IQ4_NL: scalar dequant row; gather validates then dequantizes
  only the indexed rows.
- `oracle.py` — deterministic LCG synthetic blocks + f64 oracle
  (Python floats), independent reimplementation of the formats.
- `check.py` — standalone: builds `probe` with gcc
  `-O2 -ffp-contract=off`, exchanges binary vectors with the
  oracle, checks exactness/rejections, prints PASS/FAIL + counts.
- `bench.c`/`build.sh` — GMAC/s, median of repeats, run under
  `taskset -c 0`, label [VM Xeon-8321HC t1]. Shapes: Q8_0/BF16
  matvec 2048x2048 (hidden/vocab-row scale) and 512x2048
  (expert-ish), Q8_0 matmat T=32 at both, IQ4_NL gather of 4096
  random width-128 rows from a 65536-row synthetic table.
  Buffers < 32 MB (VM RAM tight).

## Hypotheses

Written and committed before any bench/check run (CLAUDE rule 12).
Speed label [VM Xeon-8321HC t1] (Intel Xeon Platinum 8321HC,
taskset -c 0, median of repeats; parallel lanes contend, so
absolutes are indicative, exactness is the gate).

1. Dequant bit-identical to the f64 oracle rounded to f32, 100%
   of elements, for all three formats. Why exact: Q8_0/IQ4_NL
   products are f16 scale (11-bit mantissa) x small int
   (<=8-bit) = <=19-bit mantissa, exactly representable in f32;
   BF16 dequant is a bit shift (incl. inf/NaN payloads preserved).
   IQ4_NL check covers all 16 codebook values in both nibble
   positions, so a nibble-order swap cannot pass.
2. Q8_0 integer paths bitwise: matvec_q8 scalar == AVX2
   (incl. crafted qs=-128/q=127 corner, S=-520192), and matmat
   widen_b4 == per-token matvec_q8 bitwise at T=32 (same exact
   int32 block dots, same epilogue order). f32 matvec vs f64
   oracle at 512x2048: max rel err < 1e-4. Activation-quantized
   q8 matvec RMS rel err vs f32 matvec 0.3-0.6% (s438 measured
   0.39-0.43% on uniform synthetic activations).
3. BF16 matvec scalar and AVX2 each max rel err < 1e-4 vs f64
   oracle at 512x2048 (oracle uses the same bf16 values; only
   f32 accumulation order errors). Scalar vs AVX2 may differ in
   last bits; neither is claimed bitwise vs the other.
4. IQ4_NL gather == dequant of the indexed rows bitwise
   (repeated and out-of-order indices included); an out-of-range
   index returns KQ4_ERR_INDEX by name and writes nothing
   (sentinel-checked); bad cols (not multiple of 32), unknown
   type id, and IQ4_NL-matvec dispatch each return their named
   error, no fallback computes anything.
5. Speed [VM Xeon-8321HC t1], median, contention noted:
   Q8_0 matvec AVX2 2048x2048 in 3-9 GMAC/s (s438: 6.9 Gelem/s
   on EPYC; this Xeon base clock is lower, boost unknown under
   contention); Q8_0 matmat widen_b4 T=32 2048x2048 in
   5-14 GMAC/s and >= 1.5x the matvec rate (token blocking
   amortizes the per-32 reduce/epilogue; AoS f16 decode per
   token-block is the tax vs s440's SoA form); BF16 matvec AVX2
   2048x2048 in 2-8 GMAC/s (2 B/elem streamed, widen+mul+add);
   IQ4_NL gather 0.2-1.5 Gelem/s (scalar nibble + codebook
   lookup, random rows). A miss on absolutes under contention
   does not fail the lane; a matmat/matvec ratio < 1.5x would
   falsify the token-blocking claim for the AoS form.

## Results

`python3 kernels-qwen4/check.py` standalone (builds probe,
`-ffp-contract=off`): **25/25 checks PASS** (`check.txt`).
Bench: `bash build.sh && taskset -c 0 ./bench`, median of 7
rounds, two runs (`bench-run1.txt`, `bench-run2.txt`), loadavg
~3.0-3.5 on 4 vCPU both runs (parallel wave-1 lanes + resumed
shard download) — absolutes are contention-depressed and swing
±40% between runs; ratios within a run are the usable signal.

Exactness:
- Dequant bit-identical vs f64 oracle: Q8_0 262144/262144,
  IQ4_NL 262144/262144 (all 16 codebook values, both nibble
  positions), BF16 8/8 edges incl. ±inf and NaN payload.
- Q8_0 matvec f32 vs f64 oracle 512x2048: max abs 1.13e-05,
  max rel 1.16e-06. Integer q8 matvec scalar == AVX2 bitwise;
  vs exact-epilogue f64 max rel 1.97e-07; RMS rel vs f32 matvec
  0.00357. Corner qs=-128/q=127: y=-520192 exact, both paths.
- Q8_0 matmat widen_b4 == per-token matvec bitwise, T=32 and
  T=5 tail, 512x2048 (16384 outputs).
- BF16 matvec vs f64 512x2048: scalar max rel 9.44e-07,
  AVX2 max rel 3.01e-07.
- IQ4_NL gather bit-identical 32768/32768 (256 rows x 128,
  repeats/first/last incl.). Named rejections all fire:
  ERR_UNSUPPORTED (IQ4_NL matvec), ERR_TYPE (id 99), ERR_SHAPE
  (cols 1000/0/100, tokens 0), ERR_NULL, ERR_INDEX (OOB and
  negative, sentinel untouched — validate-before-write).

Speed [VM Xeon-8321HC t1], GMAC/s, run1/run2:
| kernel | 2048x2048 | 512x2048 |
|---|---|---|
| q8_matvec_f32 (scalar) | 0.367 / 0.294 | 0.541 / 0.319 |
| q8_matvec_q8 (AVX2) | 1.956 / 1.565 | 1.980 / 1.966 |
| bf16_matvec (AVX2) | 3.679 / 1.604 | 3.544 / 3.481 |
| q8_matmat_q8 T=32 (widen_b4) | 4.653 / 3.695 | 3.350 / 4.750 |
| iq4_gather 4096x128 | 0.648 / 0.524 Gelem/s | — |

Matmat/matvec_q8 ratio at 2048x2048: 2.38x / 2.36x (stable
across runs despite absolutes swinging). Re-bench in a quiet
window before quoting absolutes or sizing prefill.

## Hypotheses checked

| # | predicted | measured | verdict |
|---|---|---|---|
| 1 | dequant bit-identical 100%, all 3 formats | 262144/262144 Q8_0 + IQ4_NL, 8/8 BF16 edges | held |
| 2 | q8 scalar==AVX2 bitwise incl. -128 corner; matmat==matvec bitwise T=32; f32 max rel <1e-4; q8 RMS rel 0.3-0.6% | bitwise everywhere incl. corner S=-520192; max rel 1.16e-06; RMS rel 0.357% | held |
| 3 | BF16 scalar+AVX2 max rel <1e-4 vs f64 | 9.44e-07 / 3.01e-07 | held |
| 4 | gather bitwise; OOB named reject, writes nothing; bad shape/type/unsupported named | 32768/32768; ERR_INDEX sentinel untouched; all named errors fire | held |
| 5 | [VM Xeon-8321HC t1] q8 matvec 3-9, matmat 5-14 GMAC/s and >=1.5x matvec, bf16 2-8, gather 0.2-1.5 Gelem/s | q8 matvec 1.57-1.98, matmat 3.70-4.75 (ratio 2.36-2.38x), bf16 1.60-3.68, gather 0.52-0.65; loadavg ~3-3.5 | absolutes missed under contention (bf16/gather in range in run1); ratio claim held. Not a kernel verdict — quiet-window re-bench owed before absolutes are quoted |

Next steps (not this lane): quiet-window re-bench; SoA scale-split
repack at load (s440 form) if prefill absolutes matter; wire
dispatch into the Rattle candidate trunk; real-tensor gate once
shards land and sha256-verify.
