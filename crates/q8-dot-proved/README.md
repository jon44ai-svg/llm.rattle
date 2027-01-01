# q8-dot-proved — Q8_0 block dot proof attempt (s853, C10)

Scalar Rattle `q8_block_dot(qs: &[i8], act: &[i8]) -> i32`,
requires both length 32, ensures result equals the exact spec
sum (`specs/Lib.antt`); tight bound |dot| <= 524288 is the
`bounded` lemma in `proofs/Sums.antt` (adapted from
vnni-dot-proved, signed x signed). Loop invariant in
`proofs/Invariants.antt`; goal entries in `proofs/Lib.antt`.

Status: PROVED (s853). Dispatch proved CI 53075170976
[GH Actions, vendored proved tarball pin f7dca19] success,
all 8 targets; proved binary + oracle exact in-job. Unproved
build + oracle also PASS locally [VM EPYC-9D64]. No axioms,
no weakened contracts (CLAUDE rule 5). Scope: one scalar
32-wide block dot + bound lemma; row matvec scales/epilogue
stay outside.
