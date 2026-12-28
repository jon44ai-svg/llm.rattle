# Issue draft 04 — `--unproved` + asm explicit opt-in (interim)

**Title:** Interim: explicit opt-in to emit `asm fn` bodies in unproved builds, labelled unproved

**Labels (suggested):** enhancement, asm, cli

**File only if draft 03 (mixed-verdict linking) is deferred;
reference it.**

## Body

### Problem

Same evidence as draft 03: in an unproved build, `asm fn` silently
runs its scalar reference body (`vpmaddubsw` count 0 in binary;
Q4 dot ~1.85× slower, Q6 subblock ~37–74× slower than portable
SIMD [VM t1]). There is no flag to emit the asm body anyway.

Evidence of record: `archive/perf-q4asm-spike/README.md`,
`archive/perf-q6asm-spike/README.md`, `docs/UPSTREAM-ASKS.md` §4 in
github.com/jon44ai-svg/llm.rattle.

### Request

An explicit opt-in (flag or per-crate attribute) to emit asm bodies
in unproved builds, with the result labelled unproved wherever
verdict status is reported. We understand why this doesn't exist by
default: callers' `requires` are unchecked, and a violating caller
could make the asm read out of bounds. A boundary `requires` check,
or a loud acknowledgement in the opt-in itself, would address that
— we are asking for the explicit, labelled version, not a silent
default change.

### Impact / priority

P2, interim only. Strictly worse than draft 03 (execution without
theorem cover), strictly better than foreign-C (same body the proof
covers, one source of truth, no duplicate kernel to keep in sync).
If 03 is on a roadmap, close this in favour of it.

_Status s271 (2026-12-27): still open; final candidate s255 does not remove this ask — see README final evidence update._
