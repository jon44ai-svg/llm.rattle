# q8k-quantize — expected proof goals (s239 skeleton)

Mirror of `crates/q4k-block/PROOF-GOALS.md` shape. Goal names below
are expected, to be read from the first proved build log, not
guessed as fact. Paper source of every statement:
`proof-q8quant/PROOF.md` (s174). Nothing here is machine-checked.

## Lemma decomposition (s174 §6)

| # | Piece | Kind | Blocked on |
|---|---|---|---|
| a | Max-loop invariant: prefix amax + first attainer (strict `>`) | mechanical | f32 order/abs spec |
| b | `nearest_int` = round-half-even on `[-128, 128]` | novel | f32 add rounding + `to_bits` mantissa spec |
| c | Product bound `\|p_j\| < 127.5` under H | novel | f32 div/mul rounding specs |
| d | Array-write AllQ8/BsumsOf assembly, `[i8;256]`/`[i16;16]` forms | mechanical | list-form lemmas exist; array forms don't |
| e | Cast no-ops `i32→i8` (`[-127,127]`), `i32→i16` (`\|bsum\|≤2032`) | mechanical | — |

(b)+(c) are the s238 f32-lemmas lane and the only real blocker;
(a),(d),(e) should fall to the default tactic + omega once stated.

## Expected goals by function

1. `nearest_int`: returns (round-half-even equality via (b));
   range corollary `p ∈ [-127.5, 127.5)` → result `∈ [-127, 127]`
   — note the asymmetric edge: `127.5 → 128` is saved by the
   engine's `min(127, ·)` clamp, `-127.5 → -128` is not saved by
   anything, so (c)'s strict bound is load-bearing, not cosmetic.
2. `quantize_block` max loop: loop-j init/preserved (a), index
   bounds; zero-case returns definitional (`qs = 0`, `bsums = 0` —
   engine writes bsums where ggml leaves them unwritten, keep that).
3. `quantize_block` qs loop: loop-j preserved (pointwise set write,
   AllQ8 via (d) + per-element bound from (b)+(c)), `as i8` cast
   bound (e), signed-max element `q = -127` exactly (stretch).
4. `quantize_block` bsums loops: inner sum = `qsum_from` step,
   overflow_add (Within 2032), `as i16` cast bound (e), outer
   BsumsOf assembly (d).
5. `quantize_row` (if extracted): loop-b preserved, per-block
   requires discharge (length arithmetic `256b..256(b+1)`),
   HypothesisH per block from row-level H — decide row-level H
   statement before extracting; block-only is acceptable v1.
6. Harness `check_correctness`: known vectors (zero, amax ties
   both signs, `2^-121` boundary, FLT_MAX, all-`+127` bsum 2032)
   asserted only where contract-provable; checksum printed for the
   external oracle (q4k-block pattern).

## Anti-goals

- No widened H (exact finite-`iscale` sliver), no lower clamp added
  to make AllQ8 easier — either changes numerics vs ggml/engine and
  reopens s174 + every memcmp gate. If a clamp is ever wanted, it
  is an engine change with gen_sha re-gating, Jon's call.
- No local float model: f32 lemmas must describe codegen semantics
  or come from upstream; a convenient-but-wrong model proves
  nothing about the shipped binary.
- Thm 3/4 (d relation, reconstruction) are stretch ensures; do not
  let them block AllQ8×BsumsOf, which is what consumers require.
