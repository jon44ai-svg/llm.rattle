# VNNI decode integration design (s337, 2026-12-27)

How the s317/s329 foreign VNNI decode prototype
(`perf-vnni-decode/`) would enter the engine **if** Jon takes
the s305 option-B trust decision (`docs/DISPATCH-FOREIGN-TRUST.md`).
Design only: no engine call exists, nothing integrated, trust
decision not taken here.

## Evidence being integrated

- Exact: oracle bad=0, aggregate shards bitwise vs row-lane
  epilogue (s317); quiet gate-2 paired c_matvec
  **0.694/0.690** [VM t1], tight ranges, ~1.45× matvec,
  c_step_est ~0.74 (s329). ABI/prep/layout cost ~13% vs the
  s302 in-process 0.606 — that gap is the integration budget.
- Layout: 648.5 vs 457.7 MB aggregate (**1.417×** bytes).
  Decode is kernel-bound not DRAM-bound (s118), so bytes are
  affordable; RSS-constrained hosts need the opt-out below.

## Boundary (unchanged from prototype ABI)

`vnni_decode.h` is the whole surface: `vnni_decode_supported()`
(CPUID AVX512F/BW/VL/VNNI + OS xsave), `vnni_mat_create`
(repack once at load, runtime-checked rows%16/cols%256/ranges/
finite d), `vnni_matvec` (one token, Q8K acts in, f32 out,
bitwise = v17 epilogue), `vnni_mat_bytes/free`. The engine
side stays Rattle; only this TU is foreign and labelled
unproved in every doc/banner that mentions it.

## Engine wiring

1. Load path: after GGUF strict checks pass, for each Q4_K/
   Q6_K weight with rows%16==0 and cols%256==0, decode
   u/sc/mn/d(/dmin) into scratch and `vnni_mat_create`;
   store the opaque handle beside the existing `Weight`.
   Any NULL (unsupported CPU, shape, range) → keep the
   portable path for that tensor; never fail the load.
2. Decode path: in `matvec_q` (acts already Q8K-quantized
   once per shared input), if handle present and token count
   == 1, call `vnni_matvec`; else existing row-lane SIMD.
   Prefill (multi-token) never takes the foreign path —
   matmat is a separate, unproven-here kernel question.
3. Dispatch: measured per-machine (s133/s199/s230), not
   widest-first; autotune result cached, trust gate falls
   back to portable on distrust (s279 pattern). CLI:
   `--vnni auto|off` (default auto only if Jon opts in;
   `off` must be bit-identical to today, gen_sha pinned).
4. Memory: repacked copy coexists with GGUF bytes today
   (1.417× aggregate). Phase 2 may drop source extents for
   fully-repacked tensors (madvise/unmap) — separate gate,
   RSS measured [VM t1] before/after, not assumed.

## Gates before any default-on

- Exactness: pp128/gen128 gen_sha `6f9867799d6f` with
  `--vnni auto` and `off`; QA 30-prompt gen-id agreement
  707/707 vs v17; score byte-identical; sampler seeded IDs
  unchanged. Any mismatch = foreign path off, investigate.
- Speed: quiet paired bench [VM t1] decode vs portable
  (attempt-5/6 harness), hypothesis written first (rule 12):
  expect dec paired ~1.25–1.35× (c_step_est 0.74 ceiling,
  minus ABI), pp ~1.00 (prefill untouched). Colab [Colab tN]
  replication before quoting beyond this VM.
- Safety: ASan/UBSan build of the TU in CI exact-only step
  (SKIP-clean without AVX512-VNNI, s318 pattern); fuzz
  create/matvec argument checks; no new simplify notes.
- Proof honesty: banner + README state unproved foreign TU;
  proved crates untouched; upstream CPUID/`vpdpbusd` ask
  (s305 option A) stays open as the exit ramp — integration
  must be deletable in one PR when upstream lands.

## Non-goals

Prefill matmat, Q5_K/Q8_0 types (s321/s322 lanes), NEON
phone path, speculative verify reuse (re-gate per s303:
verify c vs VNNI decode ≈3.3 kills prompt-lookup economics).
