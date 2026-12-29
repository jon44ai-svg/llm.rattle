# s705 — RMSNorm contract proof (s42 + s175, re-derived)

Status: **paper proof + tested harness. Not machine-checked.**
The s175 jewel worktree is unreachable from this VM (no local
worktree, no `origin jewel/s175*` branch; checked 2026-12-29), so
per the overnight plan s705 fallback this proof is re-derived from
the `kernels/ref/CONTRACTS.md` draft contract and the s330 harness
findings. No ensures was weakened (CLAUDE rule 5); §3.3 records a
counterexample showing the draft *requires* was too weak and adds
the missing precondition. Machine-check blockers: §6.

## 1. What the shipped code computes

Shipped `engine-v20-residue/engine.rt` has five norm sites, all
the same arithmetic (sequential f32 sum of squares, guard, then
`y = x*w*inv` association):

| Site | n | Guard |
|---|---|---|
| `rmsnorm_into` | hidden | `guard_finite(ss, "rmsnorm_into ss")` |
| `head_norm_fast` (per head) | head_dim | `guard_finite(ss, "head_norm_fast ss")` |
| `qk_norm_rope_kv` q loop (d=128) | 128 | `guard_finite(ss, "qk_norm_rope_kv ss")` |
| `qk_norm_rope_kv` k loop (d=128) | 128 | same, second occurrence |
| `rmsnorm_quant_fused` | hidden | `guard_finite(ss, "rmsnorm_quant_fused ss")` |

`ss = fl-sum_i fl(x_i*x_i)` left-to-right;
`guard_finite(ss)`: `ss*0 != 0` fails loud (true iff ss is
inf/NaN); `inv = fl(1 / fl(sqrt(fl(fl(ss/n) + eps))))`;
`y_i = fl(fl(x_i*w_i) * inv)`. SIMD qk form splats the same scalar
`inv` and does per-lane `a*w*inv`, same association, so the scalar
proof covers it lane-wise. `harness.py` needles pin all five sites,
both qk guards, and `guard_finite(ss` count == `ss / (` count == 5
in the shipped engine, so a sixth unguarded site breaks CI.
Candidates `engine-v20-btile`/`engine-v20-stack` carry the same
5/5 (checked by grep, not edited here).

## 2. Contract

```
fn rmsnorm(x, w, eps) -> y        (u = 2^-24, gamma_n = n*u/(1-n*u))
  requires: len x == len w = n >= 1, eps > 0,
            all x_i, w_i finite,
            computed ss finite (discharged by guard, section 4),
            every intermediate normal-or-zero (no over/underflow
              in x_i^2, ss/n+eps, x_i*w_i, (x_i*w_i)*inv; 3.3),
            n*u <= 1/2
  ensures:  len y == n
            |y_i - y*_i| <= (gamma_n/2 + 6u) * |y*_i|,
            y*_i = x_i*w_i / sqrt(mean(x^2) + eps)   (exact reals)
            |y_i| <= sqrt(n)|w_i| (1 + gamma_n/2 + 6u)
  exact:    x == 0 -> y == 0;  w_i == 0 -> y_i == 0 (sign of zero
            per IEEE);  sign(y_i) = sign(x_i)sign(w_i) when both
            nonzero (inv > 0 under requires)
```

## 3. f32 proof (standard model)

Assume `fl(a op b) = (a op b)(1+delta)`, `|delta| <= u`, for
`+ - * /`, and sqrt correctly rounded hence also
`fl(sqrt(a)) = sqrt(a)(1+delta)`, `|delta| <= u` (assumption
A_sqrt: true of IEEE hardware sqrt; a Rattle spec lemma is owed,
§6). No FMA contraction: unfused multiply-add is the engine's
stated form and the needles pin the expression shape.

### 3.1 Sum of squares

Each term `fl(x_i^2) = x_i^2(1+delta_i)`, `|delta_i| <= u`; the
sequential sum of nonnegative terms accumulates at most `n-1`
further roundings on any term. Standard result (Higham):
`ss_hat = sum_i x_i^2 (1+theta_i)`, `|theta_i| <= gamma_n`, so
`ss_hat = ss*(1+theta)`, `|theta| <= gamma_n` (nonnegativity is
what makes this a relative bound on the total, no cancellation).

### 3.2 inv and y

`fl(ss_hat/n)`: one rounding (exact when n is a power of two,
e.g. 128/1024; the bound does not need it). `+ eps`: eps > 0
dilutes the relative error of the mean term, one more rounding:
`fl(mean_hat + eps) = (mean + eps)(1+phi)`,
`|phi| <= gamma_n + 2u + O(u*gamma_n)`. Sqrt halves it:
`sqrt` of that is `sqrt(mean+eps)(1+phi/2+O(phi^2))`, plus sqrt
rounding `u`, plus division rounding `u`:
`inv = inv* (1+psi)`, `|psi| <= gamma_n/2 + 3u` for `n*u <= 1/2`
(cross terms `< u` there). Two output multiplies add `2u` and
cross terms `< u`: total `|y_i - y*_i| <= (gamma_n/2 + 6u)|y*_i|`.
QED under requires. The bound is loose by design (provable, not
tight): harness worst measured fraction of bound 0.379 over the
§5 grid; CONTRACTS.md measured rel err <= 6.6e-7 at n <= 2048
vs bound `gamma_2048/2 = 6.1e-5`.

`|y_i| <= sqrt(n)|w_i|` exact: `x_i^2 <= ss = n*mean <
n*(mean+eps)`, so `|x_i|/sqrt(mean+eps) < sqrt(n)`; f32 form
follows by the relative bound. Zero/sign: `inv > 0` finite under
requires (ss finite, eps > 0 => denominator positive finite;
`1/sqrt` of it cannot overflow unless `mean+eps` underflows,
excluded by normal-intermediates), and IEEE mul sign/zero rules
give the exact clauses. Scale invariance is approximate only
(eps breaks it; harness checks it where eps is negligible) and
is not part of ensures.

### 3.3 Draft-contract gap found (requires strengthened, ensures kept)

The CONTRACTS.md draft omitted the normal-intermediates
precondition, and as drafted it is false: `n=1, x=[2], w=[2e38],
eps=1e-6` satisfies the draft requires (finite, ss=4 finite) and
`y* = 2e38/sqrt(1+eps/4)` is finite, but the engine association
`fl(x*w) = fl(4e38) = inf`, so `y = inf`, violating ensures.
Harness pins this counterexample. The `(x*inv)*w` association
(reference `rmsnorm_f32`) would avoid this instance; changing
shipped association is a numerics change (gen_sha/KL gated) and
is NOT done here — the honest fix at proof level is the added
requires, which real norm weights (|w| ~ 1) satisfy with enormous
margin. Subnormal intermediates break the relative bound the
same way (absolute error ~1e-45, relative unbounded), hence
normal-or-zero in requires rather than a slack term in ensures.

## 4. Extremes and obligation 3 discharge

Unguarded replica semantics (harness-pinned, s175 §4 findings):
ss overflow (RMS >~ 5.7e17 at n=1024, i.e. `ss > f32::MAX`)
gives `inv = 0`, silently zeroing y; NaN in x poisons ss and all
y; inf in x gives NaN at its lane, 0 elsewhere; denormals are
safe (ss underflows to 0, `inv = 1/sqrt(eps)`, y tiny finite).

Shipped engine: `guard_finite(ss)` at all five sites (§1) runs
before `inv` is computed, so overflow/NaN/inf ss **fails loud**
instead of silently zeroing/poisoning. That is exactly
`docs/PRODUCER-OBLIGATIONS.md` obligation 3's prescribed assert
("assert ss finite once per norm"), so **obligation 3 is
discharged by assert in shipped residue** (s208 P0 guards carried
forward; this row verifies + pins it, it did not add the guards).
Residual-magnitude invariant (proof instead of assert) remains
obligations P1 item 5, unclaimed. Note the guard does not cover
`x_i*w_i` overflow (§3.3) or non-finite w with finite ss; both
are outside requires and would need a w-finiteness load check to
fail loud — recorded, not silently assumed.

## 5. Evidence

`python3 proof-rmsnorm/harness.py` (CI python job): PASS
cases=888, worst_bound_fraction=0.3788 — finite grid bound/sign/
zero/scale-invariance, error bound vs f64 exact at
n in {1,2,17,128,1024,2048} x scales {1e-3,1,30,1e3},
§3.3 counterexample, extremes, shipped-engine needles incl.
5/5 guard counts. Reference tests:
`python3 -I kernels/ref/test_elementwise.py` (s41/s42).

## 6. What a machine-checked proof would need

Same blocker class as `crates/q8k-quantize` (UNPROVED, f32 spec
lemmas owed): (1) f32 slice/array spec harness — proved crates
are integer-only today (obligations P1.4); (2) sqrt/div/mul
rounding lemmas in Rattle spec (A_sqrt above; proof-f32 LEMMAS
§4 covers div/mul on paper, sqrt not yet); (3) sequential-sum
gamma_n lemma over a slice fold; (4) engine refactor to call a
standalone proved kernel — inlined sites are not covered by a
proved standalone (obligations P1.4). Until then: paper proof +
CI harness, labelled tested-not-machine-proved everywhere. A
vacuous `#[unconfined]` crate or widened requires to force green
would weaken the contract — explicitly not done.

## 7. Disposition for s42 / s175

One proof now merged in-repo covering both rows' contract;
obligation 3 discharged by shipped assert + pinned. Owners
(claude s42, jewel s175) can close their rows against this file;
machine-check remains tracked as obligations P1.4/P1.5, not as a
blocked row. If the jewel s175 proof later surfaces, diff it
against §2-§4; any stronger ensures it proves should replace
this file, any weaker one must not.
