# Issue draft 03 — Mixed verdict / proved-library linking

**Title:** Proved `asm fn` kernels cannot execute inside an unproved program — mixed-verdict linking?

**Labels (suggested):** design, verdict, asm

## Body

### Problem

Proved `asm fn` bodies only run in a verdict (whole-program proved)
build. A large unproved program that wants to call a small proved
kernel crate gets the asm fn's **scalar reference body** instead —
silently. Upstream docs state this (`rattle/logic/assembly/README.md`:
"An unproved build runs the reference"; `rattle/docs/REFERENCE.md`:
unproved modules get no verdict, so proved-kernel + unproved-engine
does not compose). The composition we need — proved kernel library,
unproved host program — does not exist.

### Evidence (llm.rattle)

Engine is a 6,451-line `--unproved` crate; kernels are proved crates
(`crates/q4k-asm`, `crates/q6k-block`). Built unproved exactly like
the engine, verbatim kernel code yields **`vpmaddubsw` count in
binary: 0** (both kernels, re-verified by objdump). Integrating
today *slows* the block dot vs portable SIMD: Q4 asm/reference
6.66 vs SIMD twin 3.60 ns/dot [VM t1] (~1.85× slower); Q6 subblock
99–154 vs 3.14–3.15 ns/dot [VM t1] (~37–74× paired; the u6
reference body doesn't vectorize). Proved routes error out:
`this step's executable has no verdict, so it needs '--unproved'`;
`rattle theorem` needs `--logic-hashes`, and the supported Bazel
path still requires proving the whole program, engine included.

Evidence of record: `archive/perf-q4asm-spike/README.md`,
`archive/perf-q6asm-spike/README.md`, `docs/UPSTREAM-ASKS.md` §3 in
github.com/jon44ai-svg/llm.rattle.

### Request (design discussion)

A verdict (or `archive`) for a proved kernel crate whose asm bodies
are emitted as machine code, linkable into an unproved program,
with the contract's `requires` either:

1. runtime-checked at the boundary, or
2. explicitly trusted-and-labelled at the call site.

Today `archive`/`link`/`build` all require `--unproved` and emit
the reference body; `object` is "machine code that no theorem
covers". We are asking what the intended composition story is —
option 1, 2, or something else — not prescribing it.

### Workaround we are avoiding

Foreign `extern "C"` maddubs via `--image`: an unproved body
behind the proved contract. That is a trust decision we would have
to label everywhere "proved" is claimed, and Q6 sizing says it
isn't even faster (orig-layout C ~13.8 GB/s vs current portable
SIMD 14.5–17.0 GB/s [VM t1]). Portable SIMD already beats the
reference body; the proved asm is the only step up.

### Impact / priority

P1, presumably large. This is the north-star composition for
llm.rattle (proved kernels in the real engine) and, we'd guess, for
anyone embedding proved kernels in a larger program. If deferred,
see companion draft 04 (`--unproved` + asm opt-in) as the cheap
interim.

Note: Q6 additionally needs a new proved kernel shape on our side
(16-wide subblock half-pads every 32-wide asm call) even after
this lands; Q4 reuses as-is. That part is ours.

_Status s271 (2026-12-27): still open; final candidate s255 does not remove this ask — see README final evidence update._
