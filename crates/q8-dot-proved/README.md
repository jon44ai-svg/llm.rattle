# q8-dot-proved — Q8_0 block dot proof attempt (s853, C10)

Scalar Rattle `q8_block_dot(qs: &[i8], act: &[i8]) -> i32`,
requires both length 32, ensures result equals the exact spec
sum (`specs/Lib.antt`); tight bound |dot| <= 524288 is the
`bounded` lemma in `proofs/Sums.antt` (adapted from
vnni-dot-proved, signed x signed). Loop invariant in
`proofs/Invariants.antt`; goal entries in `proofs/Lib.antt`.

Status: proof attempt in progress (s853). Unproved build with
vendored compiler f7dca19 + oracle PASS locally [VM EPYC-9D64].
Proved verdict comes only from the dispatch proved CI job
(vendored proved tarball); until that is green this crate is
tested-not-proved and must not be cited as proved. No axioms,
no weakened contracts to force green (CLAUDE rule 5).
