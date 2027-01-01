# xor88-s760 — XOR 0x88 unsigned nibbles to signed, one op?

Row s760 (refill H ref #33): packed Q4 nibbles `p=hi<<4|lo`,
`p^0x88` flips each nibble's sign bit: nibble `u^8` read as
signed 4-bit is `u-8`. Question: does that beat shipped
correction in `engine-v20-residue`?

## What shipped already does (finding, before experiments)

Shipped repacks at load to expanded u8 weights (Q4 `u` 0..15,
Q6 0..63) in lane=row layout; dot is `vpdpbusd` u8xs8
(`vnni_prefill.c`/`vnni_decode.c`). There is no per-element
`-8` conversion to replace: correction is per subblock —
Q6 `acc - 32*bsum` (one epi32 sub per 16 elems/token),
Q4 min term `M += mn*bsum` (one mullo+add per 32 elems).
So XOR can only win by changing the dot form: signed
weights `w'=u-8` cannot enter `vpdpbusd` (unsigned first
operand), and this host has no AVX-VNNI-INT8 `vpdpbssd`
(flags: avx512_vnni + avx_vnni only). Signed form must use
`vpmaddubsw` (maddubs: unsigned x signed) with roles
swapped: acts made unsigned `qs^0x80` (=qs+128, once per
token, amortized over rows), weights signed `w'`, then
`vpmaddwd` by 1s to epi32. Exact identity per subblock:
`sum(qs+128)w' - 128*sum(w') = sum(qs*(u-8))`, where
`128*sum(w')` is token-independent, precomputable at
repack (folds into bias/min term). Pair sums fit i16:
`|255*8+255*7| <= 4080`, no maddubs saturation.
Also: XOR alone does not materialize a signed *byte*:
`(u^8)` as a byte is 0..15, not -8..7; byte form still
needs sign-extension shifts, whereas unpack+`psubb 8`
is already one op per vector. XOR's one-op win exists
only for a consumer accepting offset-binary nibbles —
shipped `vpdpbusd`+correction already is that consumer.

Spike dir only; engine/KV/qwen4/proved untouched, no
promotion (Jo's call), notebook rule 11 not triggered.

## Hypotheses

Written/committed before any build or bench (rule 12).
Paired interleaved AB/BA micro, [VM EPYC-9D25 t1],
taskset, lane=row layout both forms, ROWS=8192 COLS=1024
Q4 subblock=32, 1 token, scale/epilogue omitted both
forms (identical), integer out per row.

- H1 identity [VM EPYC-9D25 t1]: BIT-identical int32
  rows, shipped-correction form vs XOR-signed form vs
  scalar `sum(qs*(u-8))`, all rows; exhaustive 16-value
  nibble table `signed4(u^8)=u-8`. Why: exact integer
  identity above, no saturation (bound 4080 < 32767).
- H2 speed [VM EPYC-9D25 t1]: XOR form paired median
  **0.55-0.85x** shipped, i.e. below keep gate >=1.02x
  => kill. Why: per 64 elems shipped = 1 load+1 vpdpbusd
  (+1 sub/512 elems); XOR = 1 load+1 maddubs+1 madd+
  1 add (+corr load/sub per subblock). Same weight bytes
  streamed, ~3x dot instructions; only wins if purely
  DRAM-bound, which 8 MiB repeated weights are not.
- H3 conversion [VM EPYC-9D25 t1]: packed->signed-byte
  via XOR+unpack+sign-extend is **<=1.0x** unpack+psubb
  (more ops/vector); XOR one-op claim does not survive
  byte materialization on this ISA.
- Gate: keep only if H1 exact AND H2 >=1.02x; else
  record kill. Loadavg recorded; absolutes unquotable
  under parallel night lanes, paired median only.

## Hypotheses checked

[VM EPYC-9D25 t1], taskset cpu3, bench flock, loadavg
~2.0 (parallel night lanes; absolutes swung 0.15-0.46
ms/call between sessions, paired medians only). 11
rounds AB/BA x300 calls/arm per session, 3 sessions;
raw last session in `results.txt`, build
`gcc -O3 -march=native spike.c`.

- H1 identity: **held.** Shipped == XOR == scalar
  bit-identical int32, 8192 rows; conv psubb == XOR+LUT,
  8,388,608 nibbles; exhaustive nibble table exact.
- H2 speed: **kill, magnitude failed.** Paired median
  xor/shipped **0.881x / 0.959x / 0.894x** — below the
  1.02 keep gate in all 3 sessions, but above predicted
  0.55-0.85x: maddubs+madd throughput on Zen5 is high
  enough that the form is near stream-bound parity, not
  3x-instruction-bound. Still no win: shipped correction
  is already amortized to 1 sub per subblock, and XOR
  adds a corr-vector load+sub plus 2 extra dot ops/64
  elems for zero byte savings (weights stay 1 B/elem;
  packed-nibble storage would be a different row).
- H3 conversion: **held.** XOR+LUT/psubb paired median
  0.866x / 0.977x / 0.961x, never >1.0; and the LUT
  indexed by raw `u` needs no XOR at all — the one-op
  claim is redundant on this ISA.

Verdict: **KILL s760.** No engine change. Reopen only
if a target gains signedxsigned byte dot (AVX-VNNI-INT8
`vpdpbssd`) *and* packed-nibble weight streaming (half
the bytes) is on the table — then XOR 0x88 at repack is
free and the comparison is vs unpack, not vs shipped
correction.
