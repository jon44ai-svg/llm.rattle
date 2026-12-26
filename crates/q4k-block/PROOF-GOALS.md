# q4k-block — expected proof goals (Stage B reuse shape)

Copied from `q4k-asm` (BUILD, specs/Maddubs.antt, proofs/Maddubs.antt
verbatim except crate rename `q4k_asm` -> `q4k_block`; maddubs
reference-body and harness-requires entries in proofs/Lib.antt kept).
New: spec definitions in specs/Lib.antt (`scale_of`, `min_of`,
`nibble_at`, `nibbles_from`, `qsum_from`, `BsumsOf`, `s_sum`, `m_sum`,
`q4k_S`, `q4k_M`, `Within`), `scale_min`/`u_at`/`unpack_subblock`/
`qsum16`/`bsums_of`/`block_sm` in src/main.rt, invariants for every
loop, Stage B lemmas + ruleset entries in proofs/Lib.antt.

Design choices that shape the goals:

- Unpack formulas are branchless arithmetic (% and /), mirrored term
  for term between specs and code; trailing % 64 / % 16 makes the
  6-bit/4-bit range definitional (`scale-of-le` etc. are `omega`).
  Equivalence to ggml masks/shifts for byte inputs was checked
  exhaustively (all i, all byte values; scale/min over sampled
  packed bytes) against llm-rattle-tier0/q4k-block/oracle.py.
- `bsums` is an input under `BsumsOf` (not trusted); `bsums_of`
  proves the relation. M exactness bridges via `qsum-from-split`.
- Bounds are in ensures (`Within`): |S| <= 30723840, |M| <= 2048256.
- Harness asserts only contract-provable facts; exact known vectors
  and the 257-block checksum are printed and checked externally by
  oracle.py --check (an asserted concrete checksum over generated
  data would be an unprovable goal).

Verified locally (unproved only, no proof checked): direct
source-root `rattle build --unproved -O3` (Tier-0 pattern) runs
`correctness ok`; stdout passes oracle.py --check (8 block lines +
checksum -5480483) and the printed known vectors match
q4k_block_ref.rt exactly (scale/min packing, nibble order,
+/-(30723840, 2048256), (0, 2048256)).

Expected remaining goals in a proved build (names to be read from
the build log, not guessed here; the lemmas above are in the
default tactic's rule set):

Update 2026-12-26 (proved round 5, q4k-block-round5.log): only
four functions stayed open — `scale_min` returns, `u_at` returns,
`qsum16` loop-lane-preserved + returns, `block_sm`
overflow_mul-s/add-s/mul-m/add-m + loop-j-preserved + returns.
Everything else below proved, including all Stage B lemmas.
By-hand entries answering exactly those goals were then added at
the end of proofs/Lib.antt (round-5 section: `elem-at-u`/`elem-at-q`
get_elem?→at_u/at_q bridges, `qsum-from-step`, `bsums-bridge`,
`s-term-within`/`m-term-within`, `s-sum-suc`/`m-sum-suc`, then one
`grind only`/`omega only` entry per goal). Awaiting the next
proved round; not yet verified.

1. `scale_min` / `u_at`: index bounds, cast bounds, returns
   (equality is term-for-term; `Within` from the % lemmas).
   `u_at` index arithmetic 16 + 32*(i/64) + i%32 < 144 needs
   div/mod reasoning.
2. `unpack_subblock`: loop-lane init/preserved (pointwise set
   write, AllU4 via all-u4-set + nibble-at-le), returns
   (nibbles-from-ext), u_at call requires (32*j + lane < 256),
   write index bound.
3. `qsum16`: loop-lane preserved (qsum-from step), overflow_add-acc
   (qsum-from-bound + element bound), returns (Within 2032).
4. `bsums_of`: loop-j preserved (pointwise set write), i16 cast
   bound (qsum16 ensures Within 2032), returns (BsumsOf at j = 16).
5. `block_sm`: loop-j preserved — the composition step: scale_min
   + unpack_subblock + maddubs_dot ensures against s_sum's term,
   and bsums[2j] + bsums[2j+1] = qsum_from q (32j) 32 via
   BsumsOf + qsum-from-split against m_sum's term; maddubs_dot
   requires (slice length/AllQ8 via between lemmas); overflow
   goals for scale*d_j, min*b_j, s += .., m += .. (s-sum-bound /
   m-sum-bound / bsums-bound / within-mul-pos in rule set);
   returns (q4k_S/q4k_M at j = 8, Within from the bound lemmas).
6. `make_block_q`: loop-bi/loop-qi init/preserved (AllQ8 via
   replicate/set lemmas), returns.
7. `check_correctness`: loop-j/loop-k/loop-b preserved; call
   requires for scale_min/u_at/block_sm/bsums_of on concrete and
   generated data (lengths of arrays after set writes, AllQ8 of
   replicate q127/qneg256, BsumsOf from bsums_of ensures); bound
   asserts from block_sm ensures Within. The two maddubs_dot
   requires goals keep their q4k-asm by-hand entries.
8. Lemma proof terms in proofs/Lib.antt are best-effort `grind`
   scripts (induction lemmas: nibbles-from-ext, qsum-from-split,
   qsum-from-bound, s-sum-bound, m-sum-bound, within-mul-pos);
   any that fail will surface as errors in those definitions,
   before goal discharge.
