# matvec-q6-proved — expected proof goals (Stage C reuse shape)

Copied from `q6k-block` (specs/Maddubs.antt verbatim;
proofs/Maddubs.antt with only the crate rename `q6k_block` ->
`matvec_q6_proved`; specs/Lib.antt, proofs/Lib.antt,
proofs/Invariants.antt, src/main.rt with the rename and the Stage
A/B content otherwise unchanged, including the round-5 by-hand
entries). New: spec definitions in specs/Lib.antt (`q6k_T`,
`RowBsumsOf`, `row_T`, `RowT`), `block_t`/`row_bsums_of`/`row_t`
(plus trusted unconfined `epilogue_f32`) in src/main.rt, invariants
for every new loop, Stage C lemmas (centered bound + row) and
per-function tactics in proofs/Lib.antt, one by-hand entry
(`row_t-loop-b-preserved`, adapted from matvec-proved round 5),
DESIGN.md (epilogue spec), oracle.py. No axioms, no holes, no
weakened contracts; Stage A/B contracts untouched, and the default
tactic rule set is byte-identical to q6k-block's so no proved goal
is re-priced (new lemmas enter only per-function tactics).

Design choices that shape the goals (full rationale in DESIGN.md):

- The proved result is the per-block `T_b = S_b - 32*M_b`, not
  pairs: Q6_K's centering folds inside the proved boundary, so the
  epilogue is one multiply chain per block. No integer row sum
  exists (per-block f16 d and f32 d8); nothing accumulates across
  blocks, so i32 overflow is impossible at any n; the
  n <= 1048576 cap only bounds slice indices/allocation.
- The tight bound |T_b| <= 133169152 (attained both signs) does
  not follow from the separate S/M bounds (395345920); it needs
  the centered form. `centered-term-bound` / `centered-from-bound`
  / `t-sum-bound` / `q6k-t-within` in proofs/Lib.antt carry it:
  |(u-32)*q| <= 4064 per element, |D_j - 32*B_j| <= 65024 per
  subblock, |T| <= 16*128*65024. `block_t`'s subtraction overflow
  is the loose bound (`t-from-sm-within`, `mul32-within`).
- `bsums` stays an input under a proved relation, now flat
  (`RowBsumsOf`: entry k = qsum_from qs (16k) 16);
  `row_bsums_of` proves it, `row-bsums-slice` bridges it to the
  per-block `BsumsOf` `block_t` requires. `qsum-from-between`
  carries the fit hypothesis (i + m <= end - off) without which
  the slice form is false. All row lemmas are matvec-proved's,
  with 144 -> 210 and the single-write `row-t-set-step`.
- `row_T` is defined as `q6k_T` of the `between` slices the code
  passes, so `block_t`'s ensures match the row invariant
  definitionally; the remaining preserved-step work is set-write
  pointwise reasoning (earlier blocks untouched), answered by hand
  up front as matvec-proved's round 5 forced.
- Epilogue on `MaybeNan<f32>` with the rounding `FloatCast` from
  i32 from the start (matvec-proved round 4: plain f32 cast/ops
  carry exactness/not-NaN goals that are false for
  |T_b| > 2^24 and unbounded scales).
- Harness asserts only contract-provable facts (the tight S/M
  bounds, as in q6k-block); exact T values, checksums and epilogue
  bits are printed and checked externally by oracle.py --check.

Verified locally (unproved only, no proof checked): direct
source-root `rattle build --unproved -O3` (Tier-0 pattern, crate
name `matvec_q6_proved`) runs `correctness ok`; stdout passes
oracle.py --check (34 lines: extreme T at both tight bounds
+/-133169152 plus known_hi 1007872, epilogue_bits=1280561924, row
T 0..8 equal to the q6k-block block T, row_checksum=-151618 over
n=37) and the Stage A/B known vectors/checksum (-13529861) are
unchanged. oracle.py --selftest passes (ggml mask/shift forms,
T bound attainment, T-as-f32 rounding).

Expected remaining goals in a proved build (names to be read from
the build log, not guessed here). Everything copied from q6k-block
should behave exactly as it did there; new surface is:

1. Lemma proof terms centered-term-bound / centered-from-bound /
   t-sum-bound / q6k-t-within / t-from-sm-within / mul32-within
   and the row lemmas are best-effort grind scripts; any failure
   surfaces as an error in those definitions, before goal
   discharge. Main risks: centered-term-bound's nonlinear step
   (mul-le-mul_left m hu must give the (u-32)*m bound through
   grind integers' ring normalization) and t-sum-bound's algebra
   step (scale*D - 32*scale*B = scale*(D - 32*B) by grind
   integers). qsum-from-between's head step already closed in
   matvec-proved.
2. `block_t`: overflow goals for 32*m and s - 32*m (from
   block_sm's ensures bounds via mul32-within / t-from-sm-within
   in its per-function tactic) and returns (equality definitional
   in block_sm's ensures; Within from q6k-t-within, whose premises
   -- length q = 256, AllQ8 q -- stand in the requires).
3. `row_bsums_of`: loop-k init/preserved/returns -- as
   matvec-proved, which proved with this tactic shape
   (qsum-row-bridge + row-bsums-write-step + direct-form slice
   lemmas); qsum16's contract is identical in both crates.
4. `row_t`: loop-b init/returns and the block_t call requires
   (slice lengths 210/256/16 via direct-form lemmas, AllQ8 slice,
   BsumsOf slice via row-bsums-slice); write index b < n.
   loop-b-preserved is the by-hand entry; its field names
   (block_t-t, index/index-2, deref_mut/end-value, t.is) follow
   matvec-proved's row_sm entry and are the first thing the proved
   log checks -- a wrong name fails that entry only.
5. `epilogue_f32` (unconfined, trusted): loop-pb preserved and
   index bounds, from its length requires; the harness call
   discharges those from RowT's length fact. MaybeNan arithmetic
   carries no cast/not-NaN goals (matvec-proved round 4).
6. `check_correctness` new loops (eb/eq/xb/gb/gi/gj/rb):
   preserved counter bounds; call requires for
   row_bsums_of/row_t on the extreme row (n=3, lengths
   630/768/48, AllQ8 of eqs carried in the loop-eq invariant,
   preserved by all-q8-set) and the generated row (n=37, AllQ8
   of rqs carried through loop-gb/gi/gj, gj writes bounded by
   make_block_q's AllQ8 ensures on q via elem-q8 in the
   check_correctness tactic -- matvec-proved round 2). Row bounds
   are not asserted through indexing (that needs an at_q/read
   bridge); they are RowT's Within facts plus oracle-checked
   prints.

Round 1 proved build (2026-12-26, Colab, 195.9 s) left exactly
3 errors, all in proofs/Lib.antt; everything else above checked,
including t-sum-bound's algebra step and every other field name
in the by-hand entry:

1. `centered-from-bound` suc case: `grind only (integers, ih,
   term)` did not look into `at_q q i` or the `at_u` reads inside
   `u6_at block i`, so it could not link term/ih to the unfolded
   goal. Fixed by isolating the step as `centered-step` over an
   abstract head/rest (pure integer ring normalization); the
   application matches the goal by the abbrev clauses of
   u6s_from/qs_from/dot/qsum_from. Statement unchanged.
2./3. `row_t-loop-b-preserved`: `known.t.is` (twice) -- the
   known record has no field `t`; the let binding is not a
   separate step and `end-value` already names
   `block_t-t.result`, as matvec-proved's entry needs no
   s.is/m.is. Both references removed; no other change.

No contract, invariant, rule-set or spec change; no axioms or
holes. Awaiting round 2 proved build for the verdict.

GH Actions proved build (run 52036858425) left exactly 1 error:
`t-sum-bound`'s suc-case `grind only (integers, ih.0, ih.1,
term.0, term.1)` (proofs/Lib.antt:545) stopped at grind's
4,000,000-step limit; the other four proved targets passed.
That algebra step had closed on Colab, so the goal holds but
the concrete grind (both Within sides, four hypotheses, over
the unfolded s_sum/m_sum/scale_of/dot/qsum_from terms) sits
over the step budget. Fixed structurally, as with
centered-step: the step is now `t-sum-step` over abstract
s/m/c/d/q, each Within side proved by its own
`grind only (integers, ih.side, term.side) steps 12800000`
(grind's maximum, for headroom), and `t-sum-bound` applies it,
matching the goal by the s_sum/m_sum abbrev clauses. No
contract, invariant, rule-set, spec or bound change; no axioms
or holes. Awaiting the next proved build for the verdict.

GH Actions proved dispatch 52044469431 left exactly 2 errors,
both in `t-sum-step` (proofs/Lib.antt:549-550): the abstract
step's per-side `grind only (integers, ih.side, term.side)`
found no proof, because `integers` expands `c * (d - 32 * q)`
to products of parts of `c` with parts of `(d - 32 * q)`,
which grind does not look into, so distributivity
`c * (d - 32 * q) = c * d - 32 * (c * q)` was invisible to it.
Fixed as in `centered-step-abstract`: new `mul-centered-parts`
supplies, per part `a` of `c`, the additive equation
`a * positive_part (d - 32q) + (a * negative_part d
+ 32 * (a * positive_part q)) = (a * positive_part d
+ 32 * (a * negative_part q)) + a * negative_part (d - 32q)`
(proved by grind integers + mul-sub/mul-add + new
`mul-32-comm`), and each side's grind now also gets both
instances plus `mul_comm` for the eight c-by-d/q part
products, so both bounds are linear arithmetic over the part
products in ih/term/the goal. `mul_assoc` added to the
native.Nat imports. No contract, invariant, rule-set, spec,
statement or bound change; no axioms or holes. Not checked
locally (VM RAM/Bazel limits); awaiting the coordinator's
proved redispatch for the verdict.

GH Actions proved dispatch 52045421684: the `t-sum-step` fix
proved, leaving exactly 1 error -- `block_t` returns
(src/main.rt:252, goal line 266:
`(result ≡ specs.q6k_T block.now q.now) × specs.Within result
133169152`, result = `block_sm-s.result.0 -ℤ (pos 32 *ℤ
block_sm-s.result.1)`). Everything else, including
`row_bsums_of`/`row_t`/`check_correctness`, proved in that
dispatch, so no further Stage C goal is expected to surface
behind it. `q6k-t-within` was already in
`block_t-default_tactic`, but auto did not instantiate it from
the requires, and the tight bound does not follow from
`block_sm`'s separate S/M ensures (395345920 loose). Fixed by
hand as `block_t-returns` at the end of proofs/Lib.antt (the
scale_at/qsum16-returns shape): explicit `q6k-t-within`
instance from `known.requires.1` (length q) and
`known.requires.3` (AllQ8 q) as a typed let, then the equality
and each Within side by its own `grind only (integers, ...)`
from `known.block_sm-s.ensures.value.0/.1` (the S/M equalities;
flat projections as in matvec-proved's row_sm entry) plus that
side of the bound. No contract, invariant, rule-set, spec,
statement or bound change; no axioms or holes. Not checked
locally (VM RAM/Bazel limits); awaiting the coordinator's
proved redispatch for the verdict.
