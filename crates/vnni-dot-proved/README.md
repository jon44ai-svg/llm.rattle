# vnni-dot-proved — proved AVX-512 VNNI dot (s284)

Adapted from bruce3401/llm.rattle `dot/` (Apache-2.0, LICENSE.bruce3401):
`dot(weights: &[i8], values: &[u8]) -> i32`, `vpdpbusd` 64 bytes/iter,
contract requires equal lengths ≤65,536, ensures exact integer sum.
Our Q4 values (u8 0..15) × Q8_K activations (i8 -127..127) are a subset.
Single accumulator; no unpack/scales/dispatch. Foreign code in a program
kills the verdict at pin 01736db1, so this composes into proved binaries
only, not the shipped foreign-C engine (s121).

## Hypotheses
- Proved bazel build of //examples/vnni-dot-proved:vnni_dot passes in the
  dispatch proved CI job [GH Actions] at openrattle pin 01736db1 without
  proof edits (bruce checked at anthropics 3237c149; drift is the risk).
- If it fails, failure is proof/module drift, not vpdpbusd availability
  (mnemonic + processor string verified present at pin).

## Hypotheses checked
- HELD after two rename fixes: dispatch 52267020075 [GH Actions] proved
  bazel build of all 6 targets incl. //examples/vnni-dot-proved:vnni_dot
  success on main c5a3c80. Earlier failures were rename drift only
  (Rattle.dot ghost module; fn rename broke generated dot-* proof names,
  fn restored to dot/try_dot), not vpdpbusd availability or proof drift.
