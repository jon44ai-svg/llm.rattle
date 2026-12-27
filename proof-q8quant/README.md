# proof-q8quant — s174: Q8_K quantizer bounds

**Status: proved on paper under hypothesis H, tested; NOT
machine-checked in Rattle.** See `PROOF.md` for theorems, the
outside-H counterexamples, the s173 producer obligation, and the
gap to a checked proof. No proved crate touched.

Under H (all `x` finite; `amax = 0` or `≥ 2^-121`), engine-v17
`quantize_block` guarantees: `q ∈ [-127,127]` (AllQ8; clamp and i8
cast are no-ops, signed-max element exactly `-127`),
`bsums` exact 16-sums with `|bsums| ≤ 2032` (BsumsOf, i16 cast
no-op), `d ≈ -max/127` to ~21 bits, and reconstruction
`|d·q - x| ≤ (1/2 + 2^-14)|d| ≈ amax/254`. Outside H (tiny nonzero
block, `±inf`, NaN) d/reconstruction fail and NaN's `q` is
payload-dependent — H is load-bearing, notably because there is
**no lower clamp**: `nearest_int(-127.5) = -128`.

Run: `python3 -I proof-q8quant/test_q8quant_props.py` (~13 s [VM t1],
output in `run.txt`): source-line guard tying the f32 mirror to
`engine-v17/engine.rt`, exhaustive `nearest_int` half-integer/
boundary cases + 200k random, exhaustive q-ratio sweep, ~3k random
blocks across exponent range `2^-121..2^127`, ~3k scale-sweep
blocks, in-domain extremes (FLT_MAX, `2^-121`, ties, subnormal
dust, bsum 2032 attained), outside-H characterization.
