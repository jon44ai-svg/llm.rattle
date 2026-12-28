# Dispatch foreign-C trust packet (s305, 2026-12-27)

Decision for Jon, not taken here. Question: may the engine call
foreign (C) code for ISA dispatch / VNNI dot bodies, labelled
unproved, or wait for upstream Rattle surface?

## Evidence already in repo

- s133 `archive/perf-dispatch/` [VM t1]: AVX-VNNI-256 dot loop ~1.5x AVX2
  maddubs cache-resident, ~1.3x streaming; AVX512-VNNI-512 ~1.12x
  cache but ~0.47x streaming on this VM. Widest-first is wrong;
  dispatch must be measured per machine/regime.
- s199/s230 `archive/perf-dispatch-integrate/`: library ready —
  `dispatch_init()` CPUID+XCR0 ladder (unit-tested synthetic
  machines), static-incumbent + trust-gate autotune, exact vs scalar
  oracle all rungs, 5/5 auto picks decode=avx-vnni-256 /
  prefill=avx512-vnni-512 [VM t1], auto init ~29-37 ms CPU,
  per-call indirection ~0 ns at per-tensor granularity.
  `RATTLE_DISPATCH=` forces any rung; s278 `tools/check_dispatch.py`
  gates forced rungs in CI; s279 stability: decode pick 10/10,
  prefill 8/10 (2 safe-side distrusts) [VM t1].
- Blocker: engine cannot call it. Rattle has no CPUID surface, no
  `vpdpbusd` body, asm bodies do not execute in the unproved engine
  (s121/s122, `vpmaddubsw` count 0). Upstream asks #3 mixed-verdict
  linking (P1) / #4 `--unproved`+asm opt-in (P2) in
  `UPSTREAM-ASKS.md`, drafts `upstream/03`, `upstream/04`.
- Sizing caution (UPSTREAM-ASKS #3): foreign orig-layout C maddubs
  expected below current repacked portable-SIMD rate [VM t1]; only
  upside variant is foreign VNNI over repacked layout (~200+ lines).
  Dispatch alone (CPUID pick among existing Rattle bodies) buys
  nothing until a VNNI body exists to pick.

## Options

A. **Wait upstream** (#3, else #4). Zero new trust; proved body is
   the executed body. Cost: VNNI win (~1.3x dot portion streaming
   [VM t1], engine-level gain unmeasured) deferred indefinitely.
B. **Foreign VNNI body + dispatch, labelled unproved.** Fastest
   path to the win. Trust surface: ~200+ lines C + dispatch.c
   behind the proved contract; `requires` (AllQ8, bounds) unchecked
   at boundary unless runtime-checked; every "proved" claim must
   exclude this body. Correctness rests on exactness gates
   (scalar-oracle CI, gen_sha identity), not proof.
C. **Foreign CPUID only**, Rattle bodies. Small trust surface but
   no VNNI body to select — no speed today; only useful as
   plumbing rehearsal for A/B. Not recommended alone.
D. **Static per-machine builds** (`--processor` variants, pick at
   install). No runtime trust, no dispatch; still no `vpdpbusd`
   emission from portable SIMD, so no VNNI win. Rejected as
   substitute; fine as packaging complement.

## Recommendation

A by default; B only if Jon explicitly accepts labelled-unproved
execution as interim, gated on: (1) repacked-layout VNNI prototype
beating current engine dot rate paired same-session [VM t1]
before integration, (2) boundary `requires` runtime checks or
asserts, (3) `RATTLE_DISPATCH=scalar` kill-switch + gen_sha
identity gate in CI, (4) docs/release wording never calling the
foreign body proved. Rollback = drop the foreign object; engine
reverts to portable SIMD bit-identically.
