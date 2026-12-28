# Upstream Open Rattle asks — consolidated (s186, 2026-12-27)

Everything llm.rattle currently wants from Open Rattle, in one place.
Each ask was verified against its source dir's README/DESIGN on
2026-12-27; the source dir remains the evidence of record, this file
is the index. All checks are against the pinned compiler
`01736db1` (checkout `~/workspace/openrattle-01736db1`). Bench
numbers are **[VM t1]** under parallel-worker contention unless
noted — paired ratios / instruction counts are the claims, absolutes
are not quotable without a sequential quiet-VM re-run.

| # | Ask | Source | Priority | Unlock |
|---|---|---|---|---|
| 1 | Vector f32→i32 cast or public `Simd::to_bits` bitcast | `archive/engine-v18-simdquant/` (s183) | **P1, small** | SIMD quantizer 1.11× → C-AVX2-class 2.2–2.5× |
| 2 | `advise_pages` core intrinsic (madvise surface) | `archive/perf-madvise/` (s157), `archive/perf-hugepages/` (s156) | **P1, small** | MADV_HUGEPAGE on repacked store, stream ratio 0.82–0.87 [VM t1] |
| 3 | Mixed verdict / proved-library linking (asm bodies in unproved program) | `archive/perf-q4asm-spike/` (s121), `archive/perf-q6asm-spike/` (s122) | **P1, large** | Proved maddubs asm actually executes in engine |
| 4 | `--unproved` + asm explicit opt-in (fallback if #3 is too big) | `archive/perf-q4asm-spike/` (s121) | P2 | Same execution, no theorem cover, labelled |
| 5 | aarch64 codegen + NEON/SDOT asm surface + SIMD in A64 model | `archive/perf-neon/` (s134) | P3, large | Phone path inside Rattle at all |

Explicit non-asks, measured null so upstream doesn't build them for
us: madvise `SEQUENTIAL`/`WILLNEED` (paired ×1.00±0.03 [VM t1],
`archive/perf-madvise/`), load-time `fadvise` (already exposed via
`std::os::linux::fadvise64`, buys ×0.95–0.99 cold [VM t1] — not
adopted).

---

## 1. Vector float→int cast / `Simd::to_bits` bitcast

**Evidence** (`archive/engine-v18-simdquant/README.md`): Rattle `Simd`
cannot do the C AVX2 quantizer's core step. Core `simd/casts.rt`
implements float↔int vector cast as a `by_lane` scalar loop ("MIR
has no such operation on vectors"); `floats_to_bits` is
`pub(crate)`; slice type reinterpret is a compile error (verified).
objdump of the micro bench: **0 `vcvttps2dq`**, qs loop body has 16
`vcvttss2si` + lane extracts; manual array-literal cast does not
re-vectorize. Phase split [VM t1]: qs pass 1,597 of 1,955
ns/block (~82%) is the scalar cast. Integrated SIMD quantizer is
bit-identical (gen_sha `6f9867799d6f`) but only **1.11×** micro vs
Rattle scalar [VM t1], vs perf-q8quant C AVX2 ~210 ns/block,
2.2–2.5× vs C scalar [VM t1] — that win needs `vcvttps2dq`+packs.

**Minimal API sketch** (either suffices):

```rust
// (a) true vector cast intrinsic in core simd/casts.rt
impl Simd<f32, N> { fn cast_trunc_i32(self) -> Simd<i32, N> } // vcvttps2dq
// (b) or public bitcast, quantizer's magic-number trick does the rest
impl Simd<f32, N> { pub fn to_bits(self) -> Simd<i32, N> }
```

**Workaround cost today**: none inside Rattle — `asm fn` fallback
runs the reference body in unproved builds (ask #3/#4). Engine
keeps a parity-plus drop-in; expected engine gain even with the
cast is ≤+0.4% decode / prefill-share-bound, so this is about
closing a general Simd hole cheaply, not a decode lever by itself.

**Priority: P1** — smallest surface of any ask here, general-purpose
(any float→int SIMD kernel hits it), fully measured gap.

## 2. `advise_pages(ptr, len, advice)` intrinsic

**Evidence** (`archive/perf-madvise/README.md`, `archive/perf-hugepages/README.md`):
no madvise surface exists @01736db1 — `library/os` is
lock/semaphore/thread_local/intrinsics only, `std::os::linux` has
zero madvise hits, runtime uses `SYS_MADVISE` internally for page
discard (`compiler/backend/runtime/src/pages.rt`, not exposed),
`library/mapped` is `map_pages`/`unmap_pages` only, no advice hook.
The one live use is `MADV_HUGEPAGE` on the 457,668,608 B repacked
weight store: THP collapse verified (AnonHugePages up to 446,464 kB
of 448,696 kB RSS, s157), paired huge/base stream ratio **0.822 /
0.869**, TLB-stress 0.739 / 0.805 [VM t1] (s156, two runs, every
median <1). Fragmented RepStore advise-only (38.5% coverage):
0.812–0.947 [VM t1]. Caveat: pure-stream ratios overstate engine
gain (decode compute-bound below stream ceiling); merge gated on
in-engine A/B + quiet re-run regardless.

**Minimal API sketch**:

```rust
// library/core/src/operations.rt, beside map_pages
fn advise_pages(ptr, len, advice)
// surfaced as e.g.
mapped::advise(&mut [u8], Advice::HugePage) // MADV_HUGEPAGE=14, NOHUGEPAGE=15
```

Applied in `convert_q4_nib64`/`convert_q6` right after each large
`vec![...]` alloc (before first touch), or via a `Vec<T, Mapped>`
advise hook. Step 2 (ours, no upstream need): consolidate RepStore
into one 2 MiB-aligned bump arena for 92–99.9% coverage vs 42.6%
per-alloc cap.

**Workaround cost today**: impossible in-engine; result stays
C-side. No layout change needed for step 1 once the intrinsic
exists.

**Priority: P1** — one intrinsic beside an existing one; measured
double-digit stream effect on the exact allocation shape the engine
streams per token.

## 3. Mixed verdict / proved-library linking

**Evidence** (`archive/perf-q4asm-spike/README.md`,
`archive/perf-q6asm-spike/README.md`): proved `asm fn` bodies only run in a
verdict (whole-program proved) build. Engine-v17 is `--unproved`
(6,451-line single crate, no contracts), and an unproved build
silently runs the asm fn's scalar reference body — upstream docs
say so (`rattle/logic/assembly/README.md`: "An unproved build runs
the reference"; `rattle/docs/REFERENCE.md`: unproved modules get no
verdict, so proved-kernel + unproved-engine does not compose).
Measured: verbatim `crates/q4k-asm` maddubs and `crates/q6k-block`
`maddubs_dot_u6` built unproved like the engine →
**`vpmaddubsw` count in binary: 0** (both, re-verified). Integrating
today *slows* the block dot: Q4 asm/reference 6.66 vs portable-SIMD
twin 3.60 ns/dot [VM t1] (~1.85× slower, sequential-ish re-run);
Q6 subblock 99–154 vs 3.14–3.15 ns/dot [VM t1] (~37–74× paired;
u6 reference body doesn't vectorize). Exact errors for proved
routes: `error: this step's executable has no verdict, so it needs
'--unproved'`; `rattle theorem` needs `--logic-hashes` (supported
path is Bazel in the Open Rattle tree; verdict still requires
proving the whole program, engine included).

**Minimal API sketch**: a verdict (or `archive`) for a proved
kernel crate whose asm bodies are emitted as machine code, linkable
into an unproved program, with the contract's `requires` either
runtime-checked at the boundary or explicitly trusted-and-labelled.
Today `archive`/`link`/`build` all require `--unproved` and emit
the reference body; `object` is "machine code that no theorem
covers".

**Workaround cost today**: foreign `extern "C"` maddubs via
`--image` — an *unproved* body behind the proved contract, a trust
decision for Jon, must be labelled wherever "proved" is claimed.
Q6 sizing says don't even build it: orig-layout C maddubs
(~80–120 lines) expected ~13.8 GB/s orig [VM t1], below current
r32-i8-2acci 14.5–17.0 GB/s [VM t1]; only upside variant is foreign
VNNI over repacked layout (~200+ lines, separate decision).
Portable SIMD (current engine path) already beats the reference
body. Note Q6 additionally needs a new proved kernel shape on our
side (16-wide subblock half-pads every 32-wide asm call; s32
territory) even after this ask lands — Q4 reuses as-is.

**Priority: P1** — the north-star ask (proved kernels in the real
engine), but presumably the largest upstream change; #4 is the
cheap interim.

## 4. `--unproved` + asm explicit opt-in

**Evidence**: same as #3. **Sketch**: explicit flag to emit asm
bodies in unproved builds, labelled unproved, since callers'
`requires` are unchecked (a violating caller could make asm read
out of bounds — presumably why it doesn't exist; a boundary
`requires` check or a loud opt-in acknowledgement would address
that). **Workaround cost**: as #3. **Priority: P2** — only if #3 is
deferred; strictly worse than #3 (execution without cover), strictly
better than foreign-C (same body the proof covers, one source of
truth).

## 5. aarch64 codegen + NEON/SDOT surface + A64 model SIMD

**Evidence** (`archive/perf-neon/DESIGN.md`): compiler targets are x86-only
@01736db1 — `--processor` accepts `x86-64-v3` /
`x86-64-v4+vbmi2+vnni+vpopcntdq`, `asm fn` bodies name
`for "x86-64-v3"` and the resolver errors on anything else, crates
declare `#![targets("x86_64-linux")]`. No aarch64 codegen, no NEON
intrinsic surface, no runtime feature detection for dispatch.
`arm64-model/` is a Lean 4 A64 model covering integer GP
instructions; SIMD/FP forms explicitly out of scope, so `SDOT` has
no semantics to prove against. Portable `std::simd` works unproved
on x86 but cannot emit a phone binary. Reference NEON kernel is
ready and oracle-checked (2006 cases exact S/M/T [VM], clang
aarch64 syntax-check clean); modeled decode ceiling ~38–64 tok/s
DRAM-bound on Dimensity 7050 (modeled, no phone measured).

**Minimal API sketch** (staged): (a) aarch64 codegen target +
`#![targets("aarch64-linux")]`; (b) `asm fn for "aarch64+dotprod"`
with SDOT/UDOT in the A64 model so a NEON body proves against the
shared integer contract exactly as VNNI does on x86; (c) runtime
feature detection surface (HWCAP) for dispatch. NEON overflow
obligation is trivial (|S| ≤ 30.7M, |T| ≤ 132M ≪ i32; no maddubs
saturation stage), so the proof side is lighter than x86.

**Workaround cost today**: phone path is entirely outside Rattle —
ship NEON as labelled unproved C behind the same integer contract
if/when an aarch64 host shim exists; C reference in `archive/perf-neon/` is
the spec/oracle. Additive only; nothing weakens x86 proofs.

**Priority: P3** — largest scope, gated on phone being a real
target; ask (a) alone unblocks unproved phone builds, (b) is what
makes them proved.

## 6. f32 spec lemmas (s282 draft)

**Evidence**: `proof-f32/LEMMAS.md` (s238) — paper-proved,
grid-tested lemma surface; quantizer crate skeleton +
known-vector harness ready (`crates/q8k-quantize/`, s239/s281).
**Sketch**: four independently landable core lemmas — `to_bits`
integer-window mantissa extraction (NaN excluded), spacing-1 +
monotone rounding, div/mul relative-error with explicit normality
+ subnormal absolute form, `exp` monotonicity on `x ≤ 0` (not
implied by Near32 accuracy). **Workaround cost**: none acceptable —
a local float model could drift from codegen semantics, so
`AllQ8 × BsumsOf` stays an assumed producer obligation and softmax
order stays conditional. **Priority: P1 spec.** Ready-to-file
draft: `docs/upstream/06-f32-spec-lemmas.md`; filing is Jon's call.
