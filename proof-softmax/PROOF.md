# s176 — Softmax bounds, monotonicity, max-subtraction stability

Status split up front, because this repo distinguishes proved from
tested: **nothing here is machine-checked in Rattle.** §2 is a
rigorous proof about exact reals; §3 is a rigorous proof about the
f32 algorithm *conditional* on two stated exp assumptions (A1/A2),
which the pinned Rattle core spec supports but which no proved build
of the engine checks (engine-v17 builds `--unproved`, softmax is
inlined at 6+ sites with no spec, and the proved crates explicitly
treat f32 epilogues as trusted — `crates/matvec-proved/src/main.rt`
"Trusted f32 epilogue"). §5's policy table and all quantitative
claims are property-tested (`test_softmax_props.py`, libm `expf`
mirror; `softmax_check.rt`, real Rattle core exp). A Rattle spec
sketch and the blockers to a checked proof are in §6.

## 1. What the code actually computes

Three softmaxes exist; they differ in guards, not formula.

- **Attention (engine-v17 `engine.rt`, sites at 2441, 2622, 2727,
  2844, 6096, 6280):** `mx` starts at the sentinel `-1e6`, updated
  `if scores[s] > mx`; `probs[s] = exp(scores[s] - mx)`; sequential
  `denom += probs[s]`; output `probs[s] / denom` (sometimes fused
  into the V loop, same f32 division). No NaN/inf guard.
- **Sampler (`sample_token`, 5386):** candidates sorted descending,
  `mx = cand_val[0]`, `denom += exp((cand_val[j] - mx) / temp)`,
  cumulative draw. `temp <= 0` is the greedy branch and never
  reaches the softmax.
- **Reference s45 (`kernels/ref/elementwise.py:softmax_f32`,
  CONTRACTS.md):** true max, asserts no NaN and finite max
  (so all-`-inf` and any `+inf` are *rejected*), `-inf` entries
  (masked) give 0, abs err ≤ 1e-6 vs f64.

## 2. Exact-real softmax: theorems

For `z ∈ ℝⁿ`, `n ≥ 1`, `p_i = e^{z_i} / Σ_j e^{z_j}`:

1. **Bounds.** `0 < p_i ≤ 1`, with `p_i = 1` iff `n = 1`. (Numerator
   positive, denominator = numerator + nonnegative terms.)
   Sharper: `p_i ≥ 1 / (1 + (n-1) e^{-(z_i - min_j z_j)})` and
   `p_max ≥ 1/n`, `p_max ≤ 1 / (1 + (n-1) e^{-(z_max - z_2nd)})`.
2. **Sum.** `Σ p_i = 1` exactly.
3. **Order / argmax.** `z_i ≤ z_j ⟺ p_i ≤ p_j`; equal logits give
   equal `p`; argmax is preserved including ties.
4. **Monotonicity.** `∂p_i/∂z_i = p_i(1-p_i) ∈ (0, 1/4]`, so `p_i`
   is strictly increasing in its own logit; `∂p_i/∂z_j = -p_i p_j
   ∈ [-1/4, 0)` for `j ≠ i`, strictly decreasing in every other
   logit. Jacobian `diag(p) - p pᵀ` is PSD with spectral norm
   ≤ 1/2 (attained at `p = (1/2, 1/2)`), so softmax is
   1/2-Lipschitz in ℓ₂ and `|Δp_i| ≤ (1/4)|Δz_i| + Σ_{j≠i}
   (1/4)|Δz_j|` coordinatewise. No logit change can move any
   probability faster than 1/4 per unit.
5. **Translation invariance.** `softmax(z + c·1) = softmax(z)` for
   any `c ∈ ℝ` — the licence for max-subtraction.
6. **Saturation.** If `z_max - z_j ≥ t` for all `j ≠ argmax`, then
   `p_max ≥ 1 / (1 + (n-1)e^{-t})`; a gap of 20 already gives
   `p_max ≥ 1 - 2e-9·n`.

Proofs are one-liners from positivity/monotonicity of `exp` and the
quotient rule; the Jacobian bound follows from
`vᵀ(diag(p)-ppᵀ)v = Var_p(v) ≤ (max v - min v)²/4 ≤ ‖v‖²/2`.

## 3. f32 algorithm: conditional proof

Model: IEEE-754 binary32, round-to-nearest-even, sequential denom,
`u = 2^-24`. Assumptions on `expf` (Rattle core f32 `exp`, and
libm `expf` in the mirror tests):

- **A1 (range/specials).** For `x ≤ 0` finite, `0 ≤ expf(x) ≤ 1`;
  `expf(0) = 1`; `expf(-inf) = 0`; `expf(NaN) = NaN`.
  The pinned core spec gives `Near32`: result is the rounding of a
  value within `2^-52` relative of `e^x` (plus IEEE specials),
  which implies A1. Not re-verified here against the spec text in a
  proved build.
- **A2 (monotonicity).** `x ≤ y ⟹ expf(x) ≤ expf(y)`.
  Near32 alone does **not** imply A2 for inputs whose true exps
  differ by < `2^-52` relative (adjacent f32s near 0): a
  spec-conforming exp could invert by 1 ulp there. A2 is
  property-tested instead: dense grid `[-120, 0]` step `2^-12` on
  the real Rattle exp, zero violations (`run.txt`).

Assume: `n ≥ 1`, all `z_i` finite or `-inf`, at least one finite,
and `mx` = true max (reference/sampler case; sentinel case in §5).
Then, with `e_i = expf(fl(z_i - mx))`, `D` = sequential f32 sum,
`p_i = fl(e_i / D)`:

1. **No overflow, ever.** `z_i - mx ≤ 0` exactly in reals, and
   rounding is monotone with `fl(0) = 0`, so `fl(z_i - mx) ≤ 0`
   (or `-inf` when `z_i = -inf` or the gap overflows, e.g.
   `-3e38 - 3e38`). By A1, `e_i ∈ [0, 1]`. Without subtraction,
   `expf` overflows for `z > ln(max f32) ≈ 88.72`; with it, the
   largest exp argument is exactly 0. This is the whole stability
   story: max-subtraction caps the exp range at 1 regardless of
   logit magnitude (tested at `3e38`).
2. **Denominator is safe.** The argmax term is `expf(0) = 1`
   exactly. Sequential sums of nonnegative terms satisfy
   `fl(a+b) ≥ max(a,b)` (monotone rounding), so by induction
   `1 ≤ D` and `D ≥ e_i` for every `i`; also
   `D ≤ n(1+u)^{n-1}`. No division by zero, no overflow, no
   amplification: the divisor is at least 1.
3. **Bounds.** `0 ≤ e_i/D ≤ 1` in reals and rounding is monotone
   with `fl(0)=0`, `fl(1)=1`, so **`0 ≤ p_i ≤ 1`** in f32, and
   `p_i = 0` exactly when `e_i = 0` (masked `-inf`, or gap below
   the underflow threshold ≈ 103.97, §4). `p_max ≥ fl(1/D) > 0`.
4. **Sum.** Standard nonnegative-summation bound:
   `D = S(1+δ)`, `S = Σ e_i`, `|δ| ≤ γ_{n-1} = (n-1)u/(1-(n-1)u)`
   (subnormal partial sums add ≤ `n·2^-150` absolute, negligible
   and absorbed below). Each `p_i = (e_i/D)(1+ε_i)`, `|ε_i| ≤ u`
   (or absolute error ≤ `2^-150` if `p_i` is subnormal). Summing
   in reals: **`|Σ p_i - 1| ≤ γ_{n-1}/(1-γ_{n-1}) + u + n·2^-150`**.
   Numerically: ≤ 7.7e-6 at n=128, 3.1e-5 at 512, 2.5e-4 at 4096.
   Measured worst case is 0.60 of this bound (mirror tests) and
   3.4e-6 absolute over 1600 Rattle-exp trials up to n=4096 — the
   bound is loose because denom rounding errors are one-sided-ish
   and mostly cancel in the ratio, but it is the provable one.
5. **Order preservation (needs A2).** `z_i ≤ z_j` ⟹
   `fl(z_i-mx) ≤ fl(z_j-mx)` (monotone rounding) ⟹ `e_i ≤ e_j`
   (A2) ⟹ `p_i ≤ p_j` (same positive divisor, monotone rounding).
   Equal logits give bitwise-equal `p` unconditionally (same
   computation). Strict inequality may collapse to equality —
   f32 softmax is order-preserving, not order-reflecting.
6. **Own/cross monotonicity in f32** is *not* claimed as a theorem:
   changing one logit recomputes `mx` and `D`, and rounding could
   in principle invert a sufficiently tiny exact change. Tested
   non-decreasing/non-increasing on 4001-point grids; exact version
   is §2.4.
7. **Accuracy vs exact softmax.** Combining Near32 exp error
   (`≤ u` relative after rounding, for normal results), subtraction
   rounding (`fl(z_i-mx)` errs by ≤ `u|z_i-mx|`, which only matters
   when the gap is O(1), where it contributes ≤ ~`u` relative to
   `e_i`), and §3.4: `|p_i - p*_i| = O(γ_n)` with a small constant;
   the s45 contract's flat 1e-6 abs bound is the tested form
   (measured worst 1.6e-7, mirror tests, scales to 1e5).

## 4. Underflow / saturation thresholds (f32)

- `expf(x) = 0` for `x < ln(2^-150) ≈ -103.97` (half the least
  subnormal `2^-149`); first positive result at `x ≈ -103.9719`
  measured on both Rattle exp and libm expf. So any logit more
  than ~104 below the max gets `p = 0` exactly — exact `p` there
  is `< 2^-150·n`, so the absolute error is below f32 resolution;
  relative error is 100%, which only matters if a consumer takes
  `log p` (none in engine; sampler draws from the cumulative sum).
- `expf` result is subnormal for `x < ln(2^-126) ≈ -87.34`;
  relative accuracy degrades gracefully, absolute error stays
  ≤ `2^-150`.
- Gaps ≥ ~17 already make `p_j < 4e-8`; the f32 sum-to-1 behaviour
  is unaffected because `D ≥ 1` anchors it.

## 5. Extremes policy: engine vs reference (tested, both exps)

| input | engine attention | s45 reference |
|---|---|---|
| finite, any magnitude (≤3e38) | correct, §3 | correct |
| some `-inf`, rest finite > -1e6 | `-inf` → p=0, rest correct | same |
| all `-inf` | **all NaN** (denom 0, 0/0) | rejected (assert) |
| any `+inf` | **all NaN** (`inf-inf` at argmax) | rejected |
| any NaN | **all NaN** (mx ignores it, denom poisoned) | rejected |
| all finite but ≤ -1e6, within ~104 of -1e6 | still correct: sentinel acts as the shift constant (§2.5), `D` tiny but ≥ e_max > 0; bounds §3.3 hold, sum bound degrades with subnormal `e` | correct (true max) |
| all finite, max < -1e6 - 104 | **all NaN**: every `exp(z+1e6)` underflows to 0, denom 0 | correct |
| gap > 104 below max | p=0 exactly for those | same |

The sentinel rows are the one place engine ≠ reference semantics:
attention scores are `q·k·scale` with `scale = 1/sqrt(128)`, so
scores below `-1e6` would require a broken forward pass — but then
the failure mode is silent NaN propagation into the residual
stream rather than a trap. Same for NaN/+inf scores: no guard
anywhere on the path. Recommendation (not implemented here, engine
change is out of s176 scope): assert `denom > 0 && denom == denom`
once per head, or initialise `mx = scores[0]`; either converts
silent NaN into a loud failure / correct sentinel-free behaviour.
Sampler: `temp` tiny → one-hot, huge/`+inf` → uniform, NaN temp →
NaN (tested); `temp <= 0` never reaches softmax.

## 6. What a checked Rattle proof would need

Spec sketch for a standalone kernel (not the inlined sites):

```
fn softmax(z: &[f32], p: &mut [f32])
  requires: len z == len p, len z >= 1,
            all z finite or -inf, some z finite
  ensures:  all 0 <= p_i <= 1,
            |sum p - 1| <= gamma_{n-1}/(1-gamma_{n-1}) + u,
            z_i <= z_j -> p_i <= p_j   -- needs A2 as a core lemma
```

Blockers, in order: (1) no f32-slice spec/proof harness in this
repo — proved crates are integer kernels with trusted f32
epilogues, and their spec language use is ℕ/ℤ lists; (2) A2
(exp monotonicity) is not implied by core's Near32 spec and would
need a core-side lemma about the actual exp model; (3) the engine
sites are inlined variants (paired heads, fused divide, sentinel)
inside an `--unproved` build, so even a proved standalone kernel
would not cover them without refactoring the engine to call it.
§3 is structured so each step maps to one such lemma when the
harness exists.

## 7. Evidence

- `softmax_check.rt` + `run.sh` → `run.txt`: real Rattle core exp;
  monotonicity/range grid, 1600 random trials (n ≤ 4096, scales
  0.01..1e5) bounds+sum-bound+order+equal-bitwise, extremes table
  asserted. ALL OK.
- `test_softmax_props.py`: independent libm-expf mirror; same
  properties plus own/cross monotonicity grids, translation
  invariance (holds within input-ulp scale; destroyed at shift
  1e8 by input rounding, dev 0.349 — max-subtraction cannot undo
  rounding that happened before the kernel), reference rejection
  policy, sampler temp extremes, exp thresholds. ALL OK.
- Existing s45 tests (`kernels/ref/test_elementwise.py`) unchanged
  and still the contract for a future Rattle port.
