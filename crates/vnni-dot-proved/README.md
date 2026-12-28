# vnni-dot-proved — proved AVX-512 VNNI dot (s284)

Adapted from bruce3401/llm.rattle `dot/` (Apache-2.0, LICENSE.bruce3401):
`vnni_dot(weights: &[i8], values: &[u8]) -> i32`, `vpdpbusd` 64 bytes/iter,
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
- Pending proved CI dispatch.
