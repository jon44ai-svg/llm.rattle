# s174 — Q8_K quantizer bounds

**Status: proved on paper (IEEE-754 binary32 model below), tested
against a faithful mirror; NOT machine-checked in Rattle.** No proved
crate was added or touched, no contract weakened. The engine
(`engine-v17/engine.rt:936` `quantize_block`, builds `--unproved`)
has no requires/ensures, and the proved crates take the quantizer's
output properties as *assumptions* (`AllQ8`, `BsumsOf` in
`crates/q4k-block/specs/Lib.antt:35,106`, same in q6k-block). This
note discharges those assumptions mathematically under hypothesis H
and states exactly what a machine-checked producer proof still owes
(§6). `test_q8quant_props.py` is the executable evidence (run.txt).

## 1. What the code computes

For `x[0..256]` f32: `max` = signed element of largest `|x|`, first
wins ties (`ax > amax`, strict); `amax = |max|`. If `amax == 0`:
`d = 0, qs = 0, bsums = 0`. Else, all f32:

```
iscale = fl(-127 / max)
v_j    = nearest_int(fl(iscale * x_j))     # magic-number rounding
qs_j   = min(127, v_j) as i8               # NO lower clamp
bsums_b = sum_{i<16} qs_{16b+i}  as i16
d      = fl(1 / iscale)
```

Note the sign convention: `sign(iscale) = -sign(max)`, so the signed-max
element gets `q = -127`, an opposite-sign `amax` element gets `+127`,
and `sign(d) = -sign(max)` with `d * q ≈ x`. `nearest_int(f)` adds
`C = 12582912 = 3·2^22` in f32 and extracts the low 23 mantissa bits
minus `2^22`.

**Hypothesis H.** Every `x_j` finite, and `amax = 0` or
`amax ≥ 2^-121`. (Sufficient, not necessary: the exact requirement is
`fl(127/amax)` finite, i.e. `amax ≳ 127/FLT_MAX ≈ 3.73e-37`;
`2^-121 ≈ 3.76e-37`. The sliver between also works, untested as a
theorem, included in random tests only via H.) Model: binary32,
round-to-nearest-even, `u = 2^-24`, `fl(a op b) = (a op b)(1+δ)`,
`|δ| ≤ u` for normal results; subnormal results have absolute error
`≤ 2^-150`.

## 2. Lemma (nearest_int)

For f32 `p ∈ [-128, 128]`, `nearest_int(p) = round-half-even(p)`.

*Proof.* `C + p ∈ [2^23, 2^24)`, where binary32 spacing is exactly 1,
so `fl(C+p)` is the nearest integer to `C+p`, ties to even. `C` is an
even integer, so `fl(C+p) = C + round-half-even(p)`. An integer
`y ∈ [2^23, 2^24)` is `2^23 + m` with mantissa field `m`, and the code
returns `m - 2^22 = y - (2^23 + 2^22) = y - C`. ∎

Outside the range this fails asymmetrically, which is why Thm 1's
product bound is load-bearing: `nearest_int(127.5) = 128` (saved by
the `min(127, ·)` clamp) but `nearest_int(-127.5) = -128` (no lower
clamp — would violate AllQ8 and, per proof-repack L4, overflow the
Q6 repack i16 accumulator: `8·32·128 = 32768`).

## 3. Theorems under H

**Thm 1 (AllQ8).** `qs_j ∈ [-127, 127]` for all j; the `min(127,·)`
clamp and the `as i8` cast are both no-ops. The first `amax` element
has `q = -127` exactly; any opposite-sign `amax` element has
`q = +127`.

*Proof.* Zero case trivial. Else `|iscale|` is normal:
`127/FLT_MAX ≤ |iscale| ≤ 127/2^-121 < FLT_MAX`, so
`iscale = (-127/max)(1+δ1)`, `|δ1| ≤ u`. For each j, `|x_j| ≤ amax`
(max-loop invariant: `amax` is the max of `|x|` over the prefix, and
`max` its first attainer — strict `>`), so the real product
`|iscale·x_j| ≤ 127(1+u)`, and `p_j = fl(iscale·x_j)` adds at most
another `(1+u)` (or `2^-150` absolute if subnormal):
`|p_j| ≤ 127(1+u)^2 + 2^-150 < 127.5`. By the Lemma
`v_j = round-half-even(p_j) ∈ [-127, 127]`. For the max element
`p = -127(1+δ1)(1+δ2)`, within `127·2^-23` of `-127`, rounds to
`-127`; opposite-sign `amax` symmetric. ∎

**Thm 2 (BsumsOf + i16).** `bsums_b = Σ_{i<16} qs_{16b+i}` exactly
(the code sums in i32, then casts), and `|bsums_b| ≤ 16·127 = 2032`,
so the `as i16` cast is a no-op. Bound attained (all `q = +127` in a
group). Zero case: engine writes `bsums = 0` (ggml leaves them
unwritten there — engine is strictly safer for BsumsOf).

**Thm 3 (d relation).** Nonzero case: `sign(d) = -sign(max)`;
`|iscale·max + 127| ≤ 127u`; `|d·iscale - 1| ≤ 2^-22`;
`|127|d|/amax - 1| ≤ 2^-21`. I.e. `d ≈ -max/127`, `|d| ≈ amax/127`
to ~21 bits.

*Proof.* First from `iscale = (-127/max)(1+δ1)`. `d = fl(1/iscale)`:
if normal, relative error `≤ u`; if subnormal then
`|d| ≥ 2^-121/127·(1-2^-21) > 2^-128`, so half-ulp `2^-150` is
relative `≤ 2^-22`. Hence `d·iscale = 1 + δ3`, `|δ3| ≤ 2^-22`, and
`127|d|/amax = (1+δ3)/(1+δ1)`, within `2^-21` of 1. ∎

**Thm 4 (reconstruction).** With `x̂_j = d·qs_j` in reals (the f32
epilogue multiplication in matvec is outside this statement, as in
the proved crates):
`|x̂_j - x_j| ≤ (1/2 + 2^-14)·|d|`, hence `≤ 0.00394·amax`.
Zero case exact. No elementwise relative bound (tiny `x_j` rounds
to `q = 0`); the bound is absolute at block scale, ~`amax/254`.

*Proof.* `d·qs_j - x_j = d(qs_j - p_j) + d(p_j - iscale·x_j)
+ (d·iscale - 1)x_j`. Terms: `|qs_j - p_j| ≤ 1/2` (Lemma);
`|p_j - iscale·x_j| ≤ u|iscale·x_j| + 2^-150`, times `|d|` is
`≤ u·amax(1+2^-22) + |d|2^-150`; `|d·iscale - 1|·|x_j| ≤ 2^-22·amax`.
With `amax ≤ 127|d|(1+2^-21)` (Thm 3) the last two are
`≤ 127(2^-22 + 2^-24)(1+2^-21)|d| < 2^-14|d|`. ∎

## 4. Outside H: characterized failures (tested)

H is not decoration; each clause has a counterexample where the
*d/reconstruction* conclusions die (q/bsums often still satisfy
AllQ8/BsumsOf by accident — that must not be relied on):

- **Tiny nonzero** (`amax = 2^-122`): `iscale = -inf`, `d = -0`,
  `qs = 0`, `bsums = 0`. Reconstruction error `= amax` against a
  bound of `0`. All-`q=0` because `nearest_int(±inf) = -2^22`,
  which wraps to `0` as i8, and `nearest_int(NaN)` for the zero
  entries happened to give 0 in the mirror (payload-dependent).
- **`±inf` element:** wins amax, `iscale = ∓0`, `d = ∓inf`,
  `qs = 0`. Matvec epilogue then produces inf/NaN.
- **NaN element:** never wins amax (`ax > amax` false), so `max/d`
  are computed from the finite rest; the NaN's own `q` goes through
  `nearest_int(NaN)` bit extraction — payload-dependent, unspecified
  by anything in-repo. Reconstruction of that element is meaningless.
  All-NaN block: `amax` stays 0, zero output.

So a producer discharging AllQ8/BsumsOf *for the proved kernels*
needs H (or a guard), not just the observed q range: the NaN case
shows q itself is not even specified outside H.

## 5. Producer obligation for s173 (and the proved crates)

s173's statement and `block_sm` in q4k-block/q6k-block assume, per
activation block: `length q = 256 × AllQ8 q × BsumsOf q bsums`
(proof-repack gap 4). Thms 1–2 discharge exactly this for
`quantize_block` output **provided every block fed to it satisfies
H**. The remaining obligation is therefore upstream and per-producer:

1. **Finiteness + non-tiny amax of activations** at every
   `quantize_input` call site (RMSNorm/SwiGLU outputs in engine-v17).
   Plausible (normalized activations are O(1)) but nowhere asserted
   or proved; a NaN/inf upstream silently voids the discharge.
2. **Every other producer** of `Q8K` blocks needs the same ensures or
   bit-identity with `quantize_block`: fused RMSNorm+quantize,
   fused SwiGLU+quantize (engine-v18-fusedswiglu), prefill repack
   quantize, and the SIMD quantizer (s120 design / s183 integration).
   Bit-identity transfers Thms 1–4 wholesale; anything else reopens
   §2–3, especially the missing lower clamp.
3. `quantize_input`'s `cols % 256 != 0` no-op fallback leaves `acts`
   stale — a caller-side obligation that stale blocks are never
   consumed as if freshly quantized.

## 6. Gap to machine-checked

Nothing here is checked by the Rattle prover. To close it, extract
`quantize_block` into a crate (cf. q4k-block shape) with ensures
`AllQ8 qs × BsumsOf qs bsums` (+ Thm 3/4 if f32 specs allow) under
requires H. Lemma decomposition: (a) max-loop invariant (prefix
amax/first-attainer, needs an f32 order/abs spec); (b) nearest_int
Lemma (needs f32 addition rounding + `to_bits` mantissa spec — no
in-repo spec for either); (c) product bound `|p_j| < 127.5` (f32
division/multiplication rounding specs); (d) array-write AllQ8/BsumsOf
assembly (existing `all-q8-set`-style lemmas in proved crates cover
the list form; `[i8;256]`/`[i16;16]` forms do not exist yet);
(e) cast no-op lemmas `i32→i8`, `i32→i16` from range. (b)+(c) are
the novel f32-spec work; (a),(d),(e) are mechanical. Until then:
**proved on paper under H, property/exhaustive-tested, assumed by
the machine-checked crates.**
