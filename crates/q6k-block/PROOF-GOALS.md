# q6k-block — expected proof goals (Stage B reuse shape)

Copied from `q4k-block` (BUILD shape, specs/Maddubs.antt verbatim —
the asm body is unchanged). `proofs/Maddubs.antt` is the proved
Q4_K proof with only the numeric bound lemmas generalized:
AllU4/15 → AllU6/63, term bound 1905 → 8001 (= 63·127), pair bound
3810 → 16002 (= 2·8001, still ≪ 32767 so `vpmaddubsw` cannot
saturate), chunk-lane bound 7620 → 32004, length bound
1048576 → 262144 (8001·262144 = 2097414144 < 2³¹; the Q4_K length
would overflow i32 at u ≤ 63). New: spec definitions in
specs/Lib.antt (`scale_of`, `u6_at`, `u6s_from`, `qs_from`,
`padded_u6s`, `padded_qs`, `qsum_from`, `BsumsOf`, `s_sum`,
`m_sum`, `q6k_S`, `q6k_M`, `Within`), `scale_at`/`u_at`/
`unpack_subblock`/`pad_q`/`qsum16`/`bsums_of`/`block_sm` in
src/main.rt, invariants for every loop, Stage B lemmas + ruleset
entries in proofs/Lib.antt. No axioms, no holes, no weakened
contracts.

Design choices that shape the goals:

- S/M formulation (per llm.rattle/kernels/q6k/DESIGN.md): scales
  are signed i8 per 16-weight subblock and weights are centered
  (u − 32), so S = Σ scale_j·D_j, M = Σ scale_j·bsums[j],
  T = S − 32·M, vec_dot = d_q8 · f16(d) · T outside the kernel.
  Bounds in ensures (`Within`): |S| ≤ 262176768, |M| ≤ 4161536,
  both attained (u = 63, scale = −128, q = 127).
- A subblock is 16 weights but `maddubs_dot_u6` consumes multiples
  of 32, and adjacent subblocks have different scales, so one
  32-dot over a pair cannot separate D_{2k} from D_{2k+1}. Each
  subblock dot is one asm call on zero-padded length-32 inputs
  (16 calls/block); `dot-padded` proves the padded dot equals the
  16-wide D_j. This is the correctness stepping stone, not the
  fused speed path (32-quadrant unpack + scale words in the
  `vpmaddwd`, DESIGN.md §3).
- Unpack/scale formulas are branchless arithmetic (% and /),
  mirrored term for term between specs and code; trailing % 64 /
  % 256 makes the range facts definitional (`u6-at-le` is `omega`;
  `scale-of-within` from c % 128 ≤ 127, c / 128 ≤ 1). The qh
  divisor 4^quadrant is written (1 + 3·(quadrant % 2)) ·
  (1 + 15·(quadrant / 2)). Equivalence to ggml masks/shifts was
  checked exhaustively (all 256 positions × all values of each
  byte read; all 256 scale bytes) by `oracle.py --selftest`.
- `bsums` is an input under `BsumsOf` (not trusted); `bsums_of`
  proves the relation. Unlike Q4_K no split lemma is needed:
  bsums[j] is already the 16-wide sum M's term uses.
- Harness asserts only contract-provable facts; exact known
  vectors and the 257-block checksum are printed and checked
  externally by `oracle.py --check` (an asserted concrete checksum
  over generated data would be an unprovable goal).

Verified locally (unproved only, no proof checked): direct
source-root `rattle build --unproved -O3` (Tier-0 pattern, crate
name `q6k_block`) runs `correctness ok`; stdout passes
`oracle.py --check` (20 lines, checksum −13529861) and the printed
known vectors match DESIGN.md/q6k_ref.rt exactly (scale reading
0/1/127/−128/−1, unpack order both halves, T = 1007872 all-0xFF
scales=1, T = −1040384 u=0 scales=1, (S, M) at the negative
bounds for scale=−128). `oracle.py --selftest` passes.

Expected remaining goals in a proved build (names to be read from
the build log, not guessed here; no by-hand entries were written
for them, the lemmas above are in the default tactic's rule set):

1. `maddubs_dot_u6` asm Implements: the generalized Maddubs proof.
   Risk is confined to the bound lemmas (`term-bound`, `dot-bound`,
   `dot-valid`, `chunk-lane-bound`, `pair-bits`/`nearest-pair`):
   grind/omega steps that closed at 15/1905/3810/1048576 must close
   at 63/8001/16002/262144. The instruction-semantics and
   loop-invariant structure is byte-identical to the proved Q4_K
   proof. Reference-body goals keep their by-hand entries
   (overflow from |prefix dot| ≤ 8001·i, length ≤ 262144).
2. `scale_at` / `u_at`: index bounds (192 + j < 210;
   64·(i/128) + 32·(((i%128)/32)%2) + i%32 < 210 and
   128 + 32·(i/128) + i%32 < 210 need div/mod reasoning), cast
   bounds, returns (equality is term-for-term; `Within` from
   `scale-of-within`, ≤ 63 from `u6-at-le`).
3. `unpack_subblock` / `pad_q`: loop-lane init/preserved
   (pointwise + tail-zero set writes, AllU6/AllQ8 via
   all-u6-set/all-q8-set; pad_q's written value bound comes from
   AllQ8 q at 16j + lane — `elem-q8` exists in proofs/Lib.antt but
   is not in the ruleset, add it if this goal stays open),
   returns (padded-ext-u / padded-ext-q at n = 16), u_at call
   requires (16j + lane < 256), write/read index bounds.
4. `qsum16`: loop-lane preserved (qsum-from step),
   overflow_add-acc (qsum-from-bound + element bound), returns
   (Within 2032).
5. `bsums_of`: loop-j preserved (pointwise set write), i16 cast
   bound (qsum16 ensures Within 2032), returns (BsumsOf at j = 16).
6. `block_sm`: loop-j preserved — the composition step: scale_at +
   unpack_subblock + pad_q + maddubs_dot_u6 ensures against
   s_sum's term via `dot-padded`, and BsumsOf at j against
   m_sum's term; maddubs_dot_u6 requires (length 32 from
   unpack/pad ensures, AllU6/AllQ8 likewise); overflow goals for
   scale·d_j, scale·b_j, s += .., m += .. (s-sum-bound /
   m-sum-bound / dot16-bound / bsums-bound / scale-of-within /
   within-mul in rule set); returns (q6k_S/q6k_M at j = 16,
   Within from the bound lemmas).
7. `make_block_q`: loop-bi/loop-qi init/preserved (AllQ8 via
   replicate/set lemmas), returns.
8. `check_correctness`: loop-j/loop-ka/loop-kb/loop-kc/loop-b
   preserved; call requires for scale_at/u_at/block_sm/bsums_of
   on concrete and generated data (lengths of arrays after set
   writes, AllQ8 of replicate q127, BsumsOf from bsums_of
   ensures); bound asserts from block_sm ensures Within. The two
   maddubs_dot_u6 requires goals keep their by-hand entries
   (u = 63 replicate).
9. Lemma proof terms in proofs/Lib.antt are best-effort `grind`
   scripts (induction lemmas: at-u6s-from, at-qs-from,
   padded-ext-u/q, dot-padded, dot16-bound, s-sum-bound,
   m-sum-bound, within-mul, scale-of-within); any that fail will
   surface as errors in those definitions, before goal discharge.
   `scale-of-within` and `within-mul` are the new shapes (signed
   scale); the rest mirror q4k-block lemmas that already closed.
