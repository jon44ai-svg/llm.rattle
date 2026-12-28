# Issue draft 05 — aarch64 codegen + NEON/SDOT surface

**Title:** aarch64 target: codegen, `asm fn for "aarch64+dotprod"`, SDOT in A64 model

**Labels (suggested):** enhancement, aarch64, asm, model

**File when phone is a committed target; staged ask.**

## Body

### Problem

The compiler is x86-only @`01736db1`: `--processor` accepts
`x86-64-v3` / `x86-64-v4+vbmi2+vnni+vpopcntdq`, `asm fn` bodies
name `for "x86-64-v3"` and the resolver errors on anything else,
crates declare `#![targets("x86_64-linux")]`. There is no aarch64
codegen, no NEON intrinsic surface, and no runtime feature
detection for dispatch. `arm64-model/` is a Lean 4 A64 model
covering integer GP instructions with SIMD/FP explicitly out of
scope, so `SDOT` has no semantics to prove against. Portable
`std::simd` cannot emit a phone binary.

### Evidence (llm.rattle)

A reference NEON SDOT kernel for the Q4_K/Q6_K block dots is ready
and oracle-checked: 2,006 cases exact S/M/T vs scalar oracle [VM],
clang aarch64 syntax-check clean. Modeled decode ceiling ~38–64
tok/s DRAM-bound on Dimensity 7050 (modeled, no phone measured —
we label it as such). The NEON proof obligation is lighter than
x86: no maddubs saturation stage, |S| ≤ 30.7M, |T| ≤ 132M ≪ i32.

Evidence of record: `archive/perf-neon/DESIGN.md`,
`archive/perf-neon-repack/` (layout converter, exact round-trip),
`docs/UPSTREAM-ASKS.md` §5 in github.com/jon44ai-svg/llm.rattle.

### Request (staged)

a. aarch64 codegen target + `#![targets("aarch64-linux")]`
   — alone unblocks unproved phone builds.
b. `asm fn for "aarch64+dotprod"` with SDOT/UDOT in the A64 model,
   so a NEON body proves against the shared integer contract
   exactly as VNNI does on x86 — this is what makes them proved.
c. Runtime feature-detection surface (HWCAP) for dispatch.

### Workaround today

Phone path is entirely outside Rattle: ship NEON as labelled
unproved C behind the same integer contract; our C reference is
the spec/oracle. Additive only — nothing here weakens x86 proofs.

### Impact / priority

P3, largest scope, gated on phone being a real target. Filing for
roadmap visibility; stage (a) is independently useful.

_Status s271 (2026-12-27): still open; final candidate s255 does not remove this ask — see README final evidence update._
