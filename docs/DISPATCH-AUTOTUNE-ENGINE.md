# Dispatch + autotune engine design (s340, 2026-12-27)

Design only; no engine change, no new bench. How the measured
dispatch library (`archive/perf-dispatch-integrate/`, s230) wires into
the engine once a body exists to select. Blockers unchanged:
Rattle has no CPUID surface, no `vpdpbusd` body, asm does not
execute unproved (s121/s122); wiring needs upstream surface
(drafts 03/04) or Jon's foreign-C trust decision (s305).
This doc fixes the shape so either path lands without redesign.

## Shape

```
engine init (once)
  dispatch_init(override) -> {decode_fn, prefill_fn, rung, source}
    1. RATTLE_DISPATCH override (scalar|avx2|avx-vnni-256|
       avx512-vnni-512|static|auto); unsupported -> warn + static
    2. CPUID+XCR0 ladder (explicit checks, s230 unit-tested)
    3. auto: autotune probe; static: prior table, never widest-first
  banner: dispatch=<rung> source=override|auto|static|distrust
matvec_q / matmat_any: branch once per tensor on decode_fn /
prefill_fn; never per block (indirection ~0 ns/call [VM t1], s230)
```

Regimes stay separate (decode/stream vs prefill/cache): this VM
picks vnni-256 decode, avx512-vnni-512 prefill, 5/5 auto inits
and decode 10/10 / prefill 8/10 stability [VM t1] (s230/s279).
One global rung would forfeit one of those.

## Policy invariants (from s199/s230 measured failures)

- Static incumbent wins unless challenger beats it by regime
  margin (decode 10%, prefill 5%); narrow-to-wide incumbent
  mis-picked under throttling.
- Trust gate: >2.5x spread drops implausible non-static path;
  static implausibly low -> whole regime distrusts -> static.
  Safe-side failure only: distrust never picks wrong-wide.
- Min-of-rounds, interleaved rotating order, ≥2 samples/path,
  hard budget (default 60 ms CPU class; observed auto init
  ~29-37 ms CPU [VM t1] vs ~1.21 s warm load, s158).
- Checksum chain on every probe run; mismatch/OOM -> static.
  Autotune can cost speed, never correctness or startup.
- `RATTLE_DISPATCH=scalar` is the kill-switch; forced-rung CI
  (`tools/check_dispatch.py`, s278) must cover every rung the
  engine can select, unsupported rungs SKIP.

## Exactness / proof labelling

All rungs implement one integer contract; selection cannot
change results. Gate before default-on: gen_sha identical
(`6f9867799d6f` f32 pin) under every forced rung + auto, QA
28/30 identity, `--score` byte-identical. Per-path claims:
proved AVX2 body stays proved; any foreign/unproved VNNI body
is labelled unproved in banner, docs, and release wording —
dispatch must not launder trust. Boundary `requires`
(AllQ8/bounds) runtime-checked if foreign (s305 gate 2).

## Rollout gates

1. Body exists: upstream mixed-verdict/opt-in, or Jon approves
   foreign VNNI (s317/s329 prototype: quiet c_matvec
   0.694/0.690 [VM t1], layout 1.417x — repack cost and RSS
   must be in the engine A/B, not just dot rate).
2. Engine A/B paired same-session [VM t1]: auto vs static vs
   scalar, decode + prefill, quiet conditions; dot-only ratios
   compress end-to-end (s133 caveat) — claim only measured
   engine numbers.
3. Notebook rule 11: dispatch banner/rungs added to Colab
   specs in same PR as engine wiring; Colab host varies, so
   auto pick is reported, never assumed.
4. Rollback: override to scalar/static, or drop foreign object;
   engine reverts to portable SIMD bit-identically.

Non-goals: per-tensor autotune, persistent pick cache across
machines (host variability is the point), widest-first default,
dispatch for ARM/phone (perf-neon path, upstream draft 05).
