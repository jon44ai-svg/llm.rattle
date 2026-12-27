# s238 — f32 spec lemmas (draft)

**Status: statements proved on paper from the IEEE-754 binary32 model
below and grid/property-tested; NOT machine-checked in Rattle.** This
is extraction step 1 of `docs/PRODUCER-OBLIGATIONS.md`: the lemma
surface a machine-checked `quantize_block` crate (s174 §6) and the
softmax order proof (s176 §3.5) need from core, stated so each item
can land upstream as one spec lemma. No proved crate was touched and
no contract weakened. In particular **exp monotonicity (A2) is stated
as a required core lemma, not derived here**: §5 shows it does not
follow from the accuracy spec alone.

Model: binary32, round-to-nearest-even (`fl` = rounding to binary32,
`u = 2^-24`), gradual underflow, no flush-to-zero, no excess
precision, each operation rounded once. Where a statement needs a
different assumption it says so. `test_f32_lemmas.py` is the
executable evidence (`run.txt`); it tests the model on this VM's
hardware f32 via NumPy, which is evidence about the model, not about
Rattle's prover.

## 1. `to_bits` field decomposition

For finite or infinite `x`, with `b = x.to_bits()` (u32):

```
sign     s = b >> 31
exponent e = (b >> 23) & 0xff
mantissa m = b & 0x007f_ffff
```

- `1 ≤ e ≤ 254` (normal): `x = (-1)^s · (1 + m·2^-23) · 2^(e-127)`.
- `e = 0`, `m > 0` (subnormal): `x = (-1)^s · m · 2^-149`.
- `e = 0`, `m = 0`: signed zero, sign from `s`.
- `e = 255`, `m = 0`: `±inf`. `e = 255`, `m > 0`: NaN — **no value
  statement**; NaN payload/sign through `to_bits` is unspecified for
  our purposes and every lemma below excludes NaN inputs.

Corollaries the quantizer proof consumes:

- **L1.1 (integer window).** If `y ∈ [2^23, 2^24)` then `y` is an
  integer f32 with `e = 150` and `m = y - 2^23`; hence
  `(y.to_bits() & 0x007f_ffff) = y - 2^23`. The window is sharp:
  `y = 2^24` has `m = 0` (extraction wraps), and below `2^23` the
  spacing is `1/2`, so `m` encodes half-integers, not integers.
- **L1.2 (spacing).** In `[2^k, 2^(k+1))`, `k ≥ -126`, adjacent f32s
  differ by `2^(k-23)`; subnormals and the lowest normal binade have
  spacing `2^-149`. Integers with `|n| ≤ 2^24` are exact f32s.
- **L1.3 (order).** For non-NaN `x ≤ y`, rounding is monotone:
  `a ≤ b` in reals implies `fl(a) ≤ fl(b)` whenever both roundings
  are defined (no NaN produced). Strict inequality may collapse.

*Proof.* Definitional for binary32; L1.1 is the `e = 150` row of the
normal formula: `(1 + m·2^-23)·2^23 = 2^23 + m`. ∎

Upstream ask: expose the decomposition (or at least L1.1's mantissa
extraction for the integer window) as a spec lemma about
`specs.bits.to_f32` / `to_bits`, so user proofs do not re-derive the
field layout. NaN bits must stay excluded, matching core's
`forget_nan_bits` treatment.

## 2. Addition rounding in the magic window

- **L2.1.** For real `t ∈ [2^23, 2^24)`, `fl(t)` is the nearest
  integer to `t`, ties to the even integer. (Spacing is exactly 1 by
  L1.2, and round-to-nearest-even picks the nearest representable
  value, which here is an integer.)
- **L2.2.** `fl` is exact on already-representable results and
  `fl(-t) = -fl(t)` for non-NaN `t` (sign symmetry, incl. signed
  zeros: `fl(-0) = -0`).

## 3. `nearest_int` (engine-v17 `engine.rt:931`)

```rust
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12582912.0f32;              // C = 3·2^22
    ((val.to_bits() & 0x007f_ffff) as i32) - 0x0040_0000
}
```

- **L3.1 (load-bearing form, = s174 Lemma).** For f32
  `p ∈ [-128, 128]`, `nearest_int(p) = round-half-even(p)`, in
  particular `|nearest_int(p) - p| ≤ 1/2` and the result is in
  `[-128, 128]`.
- **L3.2 (sharp domain).** The same identity holds exactly on
  `p ∈ (-2^22 - 1/2, 2^22 - 1/2)`. Both ends are sharp:
  `nearest_int(2^22 - 1/2) = -2^22` (the sum rounds up to `2^24`,
  mantissa extraction wraps, L1.1) and at `p = -2^22 - 1/2` the sum
  is `2^23 - 1/2`, below the integer window, where extraction reads
  half-integers and returns `2^22 - 1`.
- **L3.3 (asymmetry the caller must respect).**
  `nearest_int(127.5) = 128` but `nearest_int(-127.5) = -128`.
  `quantize_block` clamps only above (`min(127, ·)`), so the product
  bound `|p| < 127.5` (s174 Thm 1) is what keeps `q ≥ -127`; this
  lemma alone does not.
- **L3.4 (outside domain: unspecified for proofs).** `±inf` and NaN
  inputs produce bit-extraction artefacts (e.g.
  `nearest_int(±inf) = -2^22` on this hardware, NaN payload-dependent,
  s174 §4). No lemma is claimed; hypothesis H / P0 guards keep the
  quantizer out of this region.

*Proof of L3.1/L3.2.* `C = 3·2^22` is an even integer. For `p` in the
L3.2 domain, `C + p ∈ (2^23 - 1/2, 2^24 - 1/2)`; spacing there is
`1/2` below `2^23` and `1` above (L1.2), so `fl(C+p)` is still the
nearest integer to `C+p`, ties to even (the only tie in range,
`2^23 - 1/2` itself, is the excluded endpoint). Hence
`fl(C+p) = C + round-half-even(p)` (adding an even integer preserves
nearest-integer and tie parity), and the result lies in
`[2^23, 2^24)`, so by L1.1 extraction returns
`(fl(C+p) - 2^23) - 2^22 = fl(C+p) - C`. ∎

Upstream ask: a core lemma of L2.1's shape (rounding at spacing 1),
plus L1.1; `nearest_int` itself stays user code.

## 4. Division / multiplication rounding (s174 §6(c))

For finite f32 `a, b` and `op ∈ {+, -, ·, /}` (division needs
`b ≠ 0`), let `r = a op b` in reals:

- **L4.1 (normal result).** If `2^-126 ≤ |r|` and `fl(r)` is finite,
  `fl(r) = r·(1 + δ)`, `|δ| ≤ u = 2^-24`.
- **L4.2 (subnormal / zero result).** If `|r| < 2^-126`,
  `|fl(r) - r| ≤ 2^-150` (half the subnormal spacing); the relative
  form L4.1 is *false* here and must not be quoted.
- **L4.3 (sign).** `sign(fl(r)) = sign(r)` whenever `fl(r) ≠ 0`;
  a zero result takes the IEEE sign of `r` (e.g. `fl(-127/max)` has
  sign `-sign(max)` even when it underflows — but under H it is
  normal, s174 Thm 1).
- **L4.4 (overflow).** `|r|` above the round-to-nearest overflow
  threshold `(2 - 2^-24)·2^127` gives `fl(r) = ±inf`; between
  `FLT_MAX` and the threshold it rounds to `±FLT_MAX`. No relative
  bound is claimed across overflow.

These are exactly the forms s174 Thms 1/3/4 use: `iscale = fl(-127/max)`
and `p_j = fl(iscale·x_j)` via L4.1 (normality from H), the subnormal
`p_j` case via L4.2's `2^-150` absolute term, `d = fl(1/iscale)` via
L4.1 or the L4.2-derived relative bound in s174 Thm 3.

Upstream ask: L4.1/L4.2 as spec lemmas over the plain-floats
arithmetic specs, with the normality side condition explicit —
proofs that silently assume the relative form in the subnormal range
are the failure mode to design against.

## 5. `exp` monotonicity A2 (s176 §3) — required, not implied

Needed statement, weakest sufficient form for softmax order
preservation (s176 §3.5):

- **L5.1 (A2, required core lemma).** For f32 `x ≤ y ≤ 0` (finite or
  `-inf`), `exp(x) ≤ exp(y)`, with `exp(0) = 1`, `exp(-inf) = 0`.
  The all-`x` form `x ≤ y ⟹ exp(x) ≤ exp(y)` for non-NaN inputs is
  equally acceptable upstream; softmax only consumes `x ≤ 0`.
  Strict monotonicity is **not** required and is false in f32
  (adjacent inputs near 0 collapse to the same output).

Why it must be a core lemma rather than a corollary: the pinned
accuracy spec (`Near32`: result is the rounding of a value within
`2^-52` relative of `e^x`, plus IEEE specials — s176 §3 A1) does not
imply L5.1. For inputs whose true exps differ by less than the
tolerance band (relative gap `< 2^-51`, e.g. adjacent f32s near 0),
the two tolerance intervals overlap across an f32 rounding boundary,
so a spec-conforming `exp` could return the larger output for the
smaller input, inverting by 1 ulp. Accuracy pins each output near
its own true value; it does not pin the *order* of two outputs whose
true values are closer than the tolerance.

What is known today: A2 is grid-tested on the real Rattle core exp
(dense grid `[-120, 0]` step `2^-12`, zero violations,
`proof-softmax/run.txt`) and re-checked here on libm `expf`
(`test_f32_lemmas.py`, adjacent-bit-pattern walk near 0 included).
That is evidence the implementation is monotone, not a proof, and
softmax order preservation stays conditional until L5.1 lands
upstream (or core strengthens the exp spec to correct rounding,
which would imply L5.1 via L1.3).

Companion range facts (A1, s176 §3) do follow from Near32 and are
recorded here for the same upstream request: for finite `x ≤ 0`,
`0 ≤ exp(x) ≤ 1` and `exp(0) = 1` — the perturbed value is at most
`1 + 2^-52`, below the `1 + 2^-24` midpoint above 1, so it rounds
to at most 1; nonnegativity is rounding of a positive value.

## 6. What this unblocks, and what it does not

- With L1.1 + L2.1 + L4.1/L4.2 as core lemmas, s174's paper proof
  becomes a mechanical extraction (max-loop invariant, array
  assembly, cast no-ops — s174 §6 (a),(d),(e)); the quantize crate
  is then blocked only on that mechanical work.
- With L5.1, s176 §3.5 order preservation becomes unconditional;
  bounds/sum/stability (§3.1–3.4) already need only A1 + L1.3.
- Still not covered: f32-slice spec harness for standalone
  softmax/rmsnorm kernels, residual-stream magnitude invariant
  (discharging H by proof), NaN-bit semantics. See
  `docs/PRODUCER-OBLIGATIONS.md` P1/P2.

## 7. Upstream ask (draft)

Title: *Spec lemmas: binary32 field decomposition, spacing-1
rounding, div/mul relative-error, exp monotonicity*

1. `to_bits` decomposition (§1) or at least mantissa extraction in
   the integer window `[2^23, 2^24)` (L1.1), NaN excluded.
2. Rounding at spacing 1 (L2.1) and monotone rounding (L1.3) over
   the plain-floats specs.
3. Relative-error lemma for `+ - · /` with explicit normality side
   condition, plus the subnormal absolute-error form (L4.1/L4.2).
4. `exp` monotonicity on `x ≤ 0` (L5.1), or a correctly-rounded exp
   spec from which it follows; note Near32 accuracy alone does not
   imply it (§5).

Motivation: a verified Q8_K quantizer (`nearest_int` magic rounding,
product bound `< 127.5`) and softmax order preservation in
llm.rattle; both are proved on paper and grid-tested, blocked on
exactly these four lemma shapes. Acceptance: each lemma usable from
user crate specs without re-deriving field layout or rounding
semantics; NaN behaviour explicitly out of scope.
