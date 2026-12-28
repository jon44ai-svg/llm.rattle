# VNNI prefill trust, decode final, EVEX dispatch probe (s383–s385, 2026-12-27)

Consolidates the foreign-C VNNI question after perf-prefill4
(s368–s370) so Jon's trust decision covers decode **and** prefill
in one packet. Nothing integrated; shipped engine remains v17;
no trust decision taken here.

## Hypotheses

Written before the s385 probe run (rule 12).

- H1 (s385): on this host [VM t1], CPUID reports
  AVX512_VNNI (leaf7.0 ECX.11) + AVX512VL (leaf7.0 EBX.31) set
  and AVX_VNNI (leaf7.1 EAX.4) clear — matching `/proc/cpuinfo`
  (`avx512_vnni`, `avx512vl`, no `avx_vnni`).
- H2 (s385): EVEX-encoded `vpdpbusd` at ymm width (AVX512-VNNI
  VL form) executes and is exact [VM t1], while VEX-encoded
  `vpdpbusd` ymm (AVX-VNNI form) faults with SIGILL in a forked
  child — the s369 finding, reproduced as a dispatch probe
  rather than a bench side-effect.
- H3 (s385): `__builtin_cpu_supports` agrees with raw CPUID on
  both bits [VM t1]; if it disagrees, dispatch must use raw
  CPUID + XCR0, not the builtin.

## s383 — VNNI prefill trust packet (extends s305/s337)

perf-prefill4 priced the prefill half: token-blocked VNNI matmat
paired stream medians vs per-token vnni512 [VM t1, contended,
absolutes unquotable] — blocked-4 2.54/2.15×, blocked-8
3.25/2.51×, exact vs scalar oracle + full memcmp. Unpack,
scales and f32 epilogue were excluded, so this is a dot-loop
ceiling, not an engine prediction; a quiet rerun with the
epilogue priced in is owed before any magnitude claim.

If Jon takes the s305 option-B foreign-C trust decision, the
same labelled-unproved TU boundary as decode
(`docs/VNNI-INTEGRATION.md`) can carry a prefill matmat entry
point, with these additional gates — prefill must not ride in
on decode's evidence:

1. Exactness: pp128/gen128 gen_sha `6f9867799d6f` with the
   foreign prefill path on and off; QA gen-id agreement
   707/707 vs v17; `--score` byte-identical. Blocked-B
   accumulation order must be proven-by-test equal to the
   row-lane epilogue (integer dots are order-exact; the f32
   scale epilogue is where drift would enter).
2. Speed: quiet paired prefill bench [VM t1], hypothesis
   first, unpack/scales/epilogue included, B=8 and B=16 both
   priced; claim only if paired pp ratio range excludes 1.0.
3. Dispatch: regime split is mandatory — decode measured-picks
   the 256 rung (s133/s199), prefill measured-picks vnni512
   blocked (s369 H3 held). One global "widest VNNI" pick is
   wrong in both regimes.
4. Encoding probe: the 256 rung must be probed as EVEX-VL vs
   VEX separately (s385 below); a host can have either, both,
   or neither.
5. Layout: prefill reuses the decode repack if shapes allow;
   the 1.417× layout cost (s317) is paid once, not per regime.
   RSS gate from s337 unchanged.
6. Opt-out: `--vnni off` bit-identical to today in both
   regimes; per-tensor portable fallback on any NULL/shape
   miss; never fail the load.

Options unchanged from s305: A wait-upstream (recommended
default), B labelled-unproved foreign VNNI with the gates
above, C CPUID-only (no win), D static builds (rejected).
Prefill evidence strengthens B's upside (52.8% prefill is the
larger gap) but does not change who decides.

## s384 — decode VNNI final

Final state of the decode lane, no new bench:

- In-process ceiling: vnni512 N=1 c_matvec 0.606/0.614
  [VM t1] (s302), ~1.64× row-lane matvec.
- Foreign prototype (s317): exact oracle bad=0, aggregate
  shards bitwise vs row-lane, layout 1.417×.
- Quiet gate-2 (s329): paired c_matvec 0.694/0.690 [VM t1],
  tight ranges, ~1.45× matvec, c_step_est ~0.74; absolutes
  quotable (foreign med 22.5 ms, 28.8 GB/s). ABI/layout cost
  ~13% vs the in-process ceiling is the integration budget.
- Verify/speculation interaction: against this decode step,
  verify c ≈ 2.94, break-even α ≈ 0.73, prompt-lookup NO-GO
  (s339). Do not re-gate speculation until the denominator
  (foreign decode in or out) is decided.
- Integration design ready (s337): opaque handle, load-time
  repack with per-tensor portable fallback, decode-only
  `matvec_q` hook, `--vnni auto|off`, exactness/quiet/ASan
  gates. Blocked solely on Jon's trust decision; not bundled
  with the B+/B promotion choice.

## s385 — dispatch EVEX probe

Probe: `archive/perf-dispatch/evex_probe.c` (raw CPUID + XCR0 +
`__builtin_cpu_supports`, forked children executing EVEX-VL
ymm, VEX ymm, and EVEX zmm `vpdpbusd` with an exactness
check). Run [VM t1]: `bash archive/perf-dispatch/build-evex.sh &&
taskset -c 3 ./archive/perf-dispatch/evex_probe`, output in
`archive/perf-dispatch/evex-probe-run.txt`.

Results [VM t1] (loadavg1 1.47; `evex-probe-run.txt`):
AVX512F/BW/VL=1, AVX512_VNNI=1, AVX_VNNI=0; XCR0=0x2ff (ymm +
opmask + zmm state all enabled). EVEX ymm exact, EVEX zmm exact,
VEX ymm SIGILL. Disassembly confirms the encodings differ
(EVEX `62 f2 75 28 50 c2`, VEX `c4 e2 75 50 c2`, EVEX zmm
`62 f2 75 48 50 c2`), so the fault is the encoding, not the
instruction. Note `__builtin_cpu_supports` returns a bitmask,
not a boolean (avx512vnni=4, avx512vl=1048576 here) — dispatch
code must test `!= 0`, never `== 1`.

## Hypotheses checked

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | AVX512_VNNI+VL set, AVX_VNNI clear | leaf7.0 ECX.11=1, EBX.31=1; leaf7.1 EAX.4=0 | held |
| H2 | EVEX-VL ymm exact, VEX ymm SIGILL | EVEX ymm/zmm exact (all lanes 8); VEX ymm signal 4 | held — 256 rung on this host is EVEX-VL only |
| H3 | builtin agrees with raw CPUID | avxvnni=0, avx512vnni!=0, avx512vl!=0 | held, with bitmask-not-boolean caveat |

What it changes: dispatch probe spec is now concrete — probe
AVX512_VNNI+VL+XCR0 for the EVEX 256/512 rungs and AVX_VNNI
(leaf7.1 EAX.4) separately for the VEX 256 rung; never infer
one from the other, and never select a rung from
`/proc/cpuinfo` string matching alone. s133's host had both
encodings, this host has EVEX only, so per-machine measured
dispatch (s133/s199) must record which encoding was measured.

