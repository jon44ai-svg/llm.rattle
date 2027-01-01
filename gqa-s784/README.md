# s784 GQA KV-head reuse audit + group>2 fix behind `--attn gqa`

## Audit (shipped engine-v20-residue, engine.rt)
- group==2 (Qwen3-0.6B/1.7B: nq16/nkv8): REUSED. attn_decode_pair /
  attn_prefill_pair + f16 twins load each K/V vector once, apply to
  both query heads (register-resident q0..q7/r0..r7, o/w accumulators),
  simd and scalar_dot (--attn w) alike. Dispatch: attn_decode_simd /
  attn_prefill_simd (+f16) `if group == 2`.
- group>2 (Qwen3-4B/8B group4, 14B group5, 32B group8): MISSING.
  Fallback loops query heads j, kv=j/group, reloading the same K/V
  head `group` times per token (decode+prefill, f32+f16).
- group==1: trivially once. --attn exact / d!=128 scalar: reloads
  per head; deliberate correctness path, untouched.
- Fix: generalize pair fns to pair-blocking over any group>=2
  (heads kv*group+2p, +1; odd tail duplicates last head, identical
  writes), dispatched only under new `--attn gqa` (mode 3, SIMD dot
  like simd). Default simd/w/exact paths unchanged in arithmetic;
  group2 gqa == existing pair code. Per-head arithmetic/order
  identical => bit-identical outputs for every group.
  Pair-blocking (not full-group) because full group4 needs 32 q +
  32 out zmm > 32 registers => spills; pair keeps KV in L1/L2
  between the two pair passes over a group.

## Hypotheses (before any run)
- H1 identity [VM EPYC-9D25 t1]: --attn gqa pp128/gen128 gen_sha
  exactly 6f9867799d6f, Paris prompt correct, default mode unchanged
  same sha. Why: group2 routes to same pair arithmetic.
- H2 synthetic decode-attn kernel (C replica, AVX-512 f32x16,
  4-acc dot/8-acc V, bitwise-equal outputs asserted) paired
  interleaved [VM EPYC-9D25 t1]: group4 ctx2048 pair-blocked /
  per-head >= 1.10x; group8 ctx2048 >= 1.15x; group4 ctx128
  1.00-1.08x (KV fits cache, compute-bound). Why: KV loads halve
  (group4: 4->2 passes/head) at streaming ctx.
- H3 real paired decode [VM EPYC-9D25 t1] pp128/gen128 gqa/simd
  median 0.99-1.01x (group2: same code, A/A). Gate: keep flag iff
  H2 group4 ctx2048 >= 1.02 AND H1 exact AND H3 >= 0.99; else
  kill-record (revert engine change, keep this dir).

## Hypotheses checked
| H | predicted | measured [VM EPYC-9D25 t1] | verdict |
|---|---|---|---|
| H1 | sha 6f9867799d6f + Paris, both modes | exact in all 10 paired runs + Paris simd/gqa | held |
| H2 | g4 ctx2048 >=1.10, g8 >=1.15, g4 ctx128 1.00-1.08 | synthetic paired median g4/ctx2048 1.688 (rerun 1.725, min 1.549), g8/ctx2048 1.687, g5/ctx2048 1.473, g4/ctx128 1.423 (min 0.933, contended load~2); bitwise exact all | held, ctx128 above range (load-halving wins even cached; variance high) |
| H3 | real gqa/simd dec 0.99-1.01 | paired 5 AB/BA pp128/gen128 pp median 1.0048, dec median 1.0026 | held |

Gate PASS (>=1.02 synthetic group4 ctx2048, exact, no real
regression): keep `--attn gqa` behind flag, default unchanged.
Not promoted/default-flipped: no group>2 real model on VM to
validate e2e; flip decision owed when 4B+ lands. Bench:
bench_gqa.c (gcc -O3 -mavx512f -ffp-contract=off), run_paired.py.
