# matvec-proved — expected proof goals (Stage C reuse shape)

Copied from `q4k-block` (specs/Maddubs.antt, proofs/Maddubs.antt
verbatim; specs/Lib.antt, proofs/Lib.antt, proofs/Invariants.antt,
src/main.rt with crate rename `q4k_block` -> `matvec_proved` and the
Stage A/B content otherwise unchanged, including the round-5
by-hand entries). New: spec definitions in specs/Lib.antt
(`RowBsumsOf`, `row_S`, `row_M`, `RowSM`), `row_bsums_of`/`row_sm`
(plus trusted unconfined `epilogue_f32`) in src/main.rt, invariants
for every new loop, Stage C lemmas `qsum-from-between` /
`row-bsums-slice` + ruleset entries in proofs/Lib.antt, DESIGN.md
(epilogue spec), oracle.py. No axioms, no holes, no weakened
contracts; Stage A/B contracts untouched.

Design choices that shape the goals (full rationale in DESIGN.md):

- No integer row sum exists (per-block f16 d/dmin and f32 d8), so
  the proved result is the interleaved per-block pairs and the f32
  epilogue is trusted-but-specified. Nothing accumulates across
  blocks, so i32 overflow is impossible at any n; the
  n <= 1048576 cap only bounds slice indices/allocation.
- `bsums` stays an input under a proved relation, now flat
  (`RowBsumsOf`: entry k = qsum_from qs (16k) 16);
  `row_bsums_of` proves it, `row-bsums-slice` bridges it to the
  per-block `BsumsOf` `block_sm` requires. `qsum-from-between`
  carries the fit hypothesis (i + m <= end - off) without which
  the slice form is false.
- `row_S`/`row_M` are defined as `q4k_S`/`q4k_M` of the `between`
  slices the code passes, so `block_sm`'s ensures match the row
  invariant definitionally; the remaining preserved-step work is
  set-write pointwise reasoning (earlier blocks untouched).
- Harness asserts only contract-provable facts (the tight bounds);
  exact pairs, checksums and epilogue bits are printed and checked
  externally by oracle.py --check.

Verified locally (unproved only, no proof checked): direct
source-root `rattle build --unproved -O3` (Tier-0 pattern, crate
name `matvec_proved`) runs `correctness ok`; stdout passes
oracle.py --check (14 lines: 3 extreme pairs at the tight bounds,
epilogue_bits=1269708627, row pairs 0..8 equal to the q4k-block
block pairs, row_checksum=-2168985 over n=37) and the Stage A/B
known vectors/checksum (-5480483) are unchanged. oracle.py
--selftest passes (ggml mask/shift forms, independent of the spec
arithmetic).

Expected remaining goals in a proved build (names to be read from
the build log, not guessed here; no by-hand entries were written
for the new goals, the lemmas above are in the default tactic's
rule set). Everything copied from q4k-block should behave exactly
as it did there; new surface is:

1. `row_bsums_of`: loop-k init/preserved/returns — qsum16 ensures
   on the slice against qsum_from qs (16k) 16 via
   qsum-from-between plus div/mod (256*(k/16) + 16*(k%16) = 16k);
   qsum16 call requires (slice length 256 via between-length,
   AllQ8 slice via all-q8-between, k%16 < 16); i16 cast bound
   (qsum16 Within 2032); write index k < 16n; vec length 16n.
2. `row_sm`: loop-b init/preserved/returns — the composition step:
   block_sm ensures against row_S/row_M, set writes at 2b/2b+1
   preserving earlier pairs (get_or-set same/ne reasoning);
   block_sm call requires (slice lengths 144/256/16 via
   between-length, AllQ8 slice, BsumsOf slice via
   row-bsums-slice); write indices 2b, 2b+1 < 2n; returns is
   RowSM at b = n.
3. `epilogue_f32` (unconfined, trusted): loop-pb preserved and
   index bounds, from its length requires (sm = 2 * length d);
   the harness call discharges those from RowSM's length fact.
4. `check_correctness` new loops (eb/eq/xb/gb/gi/gj/rb):
   preserved counter bounds; call requires for
   row_bsums_of/row_sm on the extreme row (n=3, lengths
   432/768/48, AllQ8 of eqs carried in the loop-eq invariant,
   preserved by all-q8-set) and the generated row (n=37, AllQ8
   of rqs carried through loop-gb/gi/gj, gj writes bounded by
   make_block_q's AllQ8 ensures on q). Row bounds are not
   asserted through indexing (that needs an at_q/read bridge);
   they are RowSM's Within facts plus oracle-checked prints.
5. Lemma proof terms qsum-from-between / row-bsums-slice are
   best-effort grind scripts; any failure surfaces as an error in
   those definitions, before goal discharge. qsum-from-between's
   head step (at_q of between via elements/lengths under the fit
   hypothesis) is the main risk.

Round 2 (proved build, 3 errors; log tail preserved only the last,
check_correctness loop-gj-preserved): the read q[gj] carries only
the i8 range [-128, 127], so AllQ8 of rqs after the write needs
the elem-q8 bridge from make_block_q's AllQ8 ensures. Fix in
proofs/Lib.antt, no contract/invariant change: elem-q8 (now pub)
joins the default rule set, plus qsum-row-bridge /
row-slice-bound (row_bsums_of's div/mod slice window) and
row-bsums-set-step / row-sm-set-step (pointwise invariant steps
over the set writes). Awaiting proved rebuild to confirm the
other two errors were row_bsums_of / row_sm as inferred.

Round 3 (proved build, 1 error): qsum-row-bridge's grind hit its
case-split depth limit unfolding the 16-wide qsum; fixed by
rewriting with qsum-from-between + the div/mod index equation.

Round 4 (proved build, 2 errors; log tail only): the visible,
last error is epilogue_f32's cast-acc / not_nan_* goals. Those
are false as stated for plain f32 (S_b as f32 rounds for
|S_b| > 2^24; unbounded scales can overflow to infinities whose
difference is NaN), so no proof exists without changing the
code or strengthening requires. Fix: epilogue arithmetic on
MaybeNan<f32> with the rounding FloatCast from i32 (same IEEE
ops/bits for non-NaN results; requires/ensures unchanged, integer
contracts untouched). Errors print in source order and epilogue
is last, so check_correctness now proves and the other error is
row_bsums_of or row_sm (truncated tail does not say which).
Both row functions now get per-function tactics
(row_bsums_of-default_tactic / row_sm-default_tactic: default set
plus direct-form slice length/AllQ8/end/write lemmas whose
premises stand in the goals' contexts), so grind no longer has
to chain between-length + row-slice-bound + all-q8-between or
instantiate div/mod facts itself. Awaiting proved rebuild; if a
row goal remains, its full goal text is needed (capture the
whole log, not the tail).

Round 5 (proved build, 1 error; log tail): the epilogue fix and
row_bsums_of now prove; the sole remaining goal is row_sm
loop-b-preserved. The row_sm tactic still had to chain the two
nested deref_mut write chains (out[2b] = s, out[2b + 1] = m)
into the quantified pointwise invariant and instantiate
row-sm-set-step itself. Fix in proofs/Lib.antt, no contract /
invariant / rule-set change: a by-hand row_sm-loop-b-preserved
entry split per invariant component (length via the
before/end-value/after equation chain plus length-set twice;
b + 1 ≤ n from the loop test; pointwise via an explicit
row-sm-set-step instance whose s/m premises are block_sm's
ensures identified with row_S/row_M through the slice index
ensures, Within premises from block_sm's ensures bounds).
Awaiting proved rebuild to confirm; not yet verified.
