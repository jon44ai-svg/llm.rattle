# Issue draft 02 — `advise_pages` intrinsic (madvise surface)

**Title:** No madvise surface: add `advise_pages(ptr, len, advice)` beside `map_pages`

**Labels (suggested):** enhancement, os, core

## Body

### Problem

There is no way to call `madvise(2)` from Rattle @`01736db1`:
`library/os` is lock/semaphore/thread_local/intrinsics only,
`std::os::linux` has zero madvise hits, the runtime uses
`SYS_MADVISE` internally for page discard
(`compiler/backend/runtime/src/pages.rt`, not exposed), and
`library/mapped` exposes `map_pages`/`unmap_pages` with no advice
hook.

### Evidence (llm.rattle)

The live use is `MADV_HUGEPAGE` on a 457,668,608 B repacked weight
store streamed every decode token. THP collapse verified
(AnonHugePages up to 446,464 kB of 448,696 kB RSS); paired
huge/base stream ratio **0.822 / 0.869**, TLB-stress 0.739 / 0.805
[VM t1], two runs, every median <1. Fragmented-store advise-only
(38.5% coverage): 0.812–0.947 [VM t1]. Caveat we state ourselves:
pure-stream ratios overstate engine gain (decode is compute-bound
below the stream ceiling); in-engine A/B is our gate regardless —
but today the experiment cannot even be run in-engine.

Measured nulls so scope stays minimal: `SEQUENTIAL`/`WILLNEED`
paired ×1.00±0.03 [VM t1] — not requested. `fadvise64` already
exists and buys nothing here — not requested.

Evidence of record: `archive/perf-madvise/README.md`,
`archive/perf-hugepages/README.md`, `docs/UPSTREAM-ASKS.md` §2 in
github.com/jon44ai-svg/llm.rattle.

### Request

```rust
// library/core/src/operations.rt, beside map_pages
fn advise_pages(ptr, len, advice)
// surfaced as e.g.
mapped::advise(&mut [u8], Advice::HugePage) // MADV_HUGEPAGE=14, NOHUGEPAGE=15
```

A `Vec<T, Mapped>` advise hook (applied after alloc, before first
touch) would serve the same need. No layout change is required on
our side for the advise-only step.

### Impact / priority

P1, small: one intrinsic beside an existing one, measured
double-digit stream effect on exactly the allocation shape a
streaming kernel touches per token. General-purpose (any large
streamed arena).

### Acceptance

Engine can advise its repacked store; AnonHugePages coverage and
paired in-engine decode A/B measurable.

_Status s271 (2026-12-27): still open; final candidate s255 does not remove this ask — see README final evidence update._
