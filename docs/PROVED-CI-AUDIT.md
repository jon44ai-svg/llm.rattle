# Proved-crate CI audit (s343, 2026-12-27) [VM static audit]

`tools/check_proved_ci.py` (wired into the python CI job) asserts:
all 5 proved crates (q4k-asm, q4k-block, q6k-block,
matvec-proved, matvec-q6-proved) have BUILD.bazel, are staged,
bazel-built and run with oracle checks in ci.yml; the proved job
stays dispatch/schedule-only (never push — cold ~11m41s, s319);
compiler sha256-verified; Bazel cache key includes `crates/**`;
all actions SHA-pinned. `crates/q8k-quantize` is a skeleton
(s239, nothing compiled/proved) and the gate fails if it leaks
into the proved job. Gap unchanged from s319: a proof-breaking
PR merges on push gates, caught at next dispatch/weekly run.
This audit proves nothing itself; it catches CI drift.
