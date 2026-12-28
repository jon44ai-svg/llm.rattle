# Issue draft 01 — Vector f32→i32 cast (or public `Simd::to_bits`)

**Title:** Simd: no vector float→int cast — `by_lane` scalar loop, `floats_to_bits` is `pub(crate)`

**Labels (suggested):** enhancement, simd, core

## Body

### Problem

`Simd<f32, N>` cannot convert to `Simd<i32, N>` as a vector
operation. Core `simd/casts.rt` implements the cast as a `by_lane`
scalar loop ("MIR has no such operation on vectors"),
`floats_to_bits` is `pub(crate)`, and slice type reinterpret is a
compile error (all verified against `01736db1`). Any float→int
SIMD kernel — quantizers are the canonical case — scalarizes at
exactly its hot step.

### Evidence (llm.rattle, Qwen3 inference engine)

A SIMD Q8_K activation quantizer integrated into the engine is
bit-identical to scalar (gen_sha `6f9867799d6f`) but only **1.11×**
micro vs Rattle scalar [VM t1], where the equivalent C AVX2 kernel
is 2.2–2.5× vs C scalar (~210 ns/block) [VM t1]. objdump of the
micro bench: **0 `vcvttps2dq`**; the qs loop body is 16
`vcvttss2si` + lane extracts, and a manual array-literal cast does
not re-vectorize. Phase split [VM t1]: the qs pass is 1,597 of
1,955 ns/block (~82%) — i.e. the scalar cast *is* the kernel.

Evidence of record: `engine-v18-simdquant/README.md`,
`archive/perf-q8quant/` (C reference), `docs/UPSTREAM-ASKS.md` §1 in
github.com/jon44ai-svg/llm.rattle.

### Request (either suffices)

```rust
// (a) true vector cast intrinsic in core simd/casts.rt
impl Simd<f32, N> { fn cast_trunc_i32(self) -> Simd<i32, N> } // vcvttps2dq
// (b) or public bitcast — the magic-number rounding trick does the rest
impl Simd<f32, N> { pub fn to_bits(self) -> Simd<i32, N> }
```

(b) is presumably a one-line visibility change and unblocks the
quantizer fully; (a) is the general fix.

### Impact / priority

P1, small. Engine gain by itself is ≤+0.4% decode — this is about
closing a general Simd hole cheaply: every float→int SIMD kernel
hits it, and today there is no in-language workaround (`asm fn`
runs its reference body in unproved builds).

### Acceptance

Quantizer micro bench emits `vcvttps2dq` (or bitcast+magic
equivalent), qs pass vectorizes, bit-identical output preserved.

_Status s271 (2026-12-27): still open; final candidate s255 does not remove this ask — see README final evidence update._
