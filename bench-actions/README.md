# bench-actions — s454 fair bench on GitHub Actions

Jon 2026-12-28 08:08 IST: pull latest, then bench newest vs kvauto
vs engine-v19 vs ggml, on GitHub Actions (not locally). Main at
claim: `83ceeed` (PR #289); newest/shipped is
`engine-v19-kvauto-decode2` (promoted s660 08:06 IST), previous
shipped `engine-v19-kvauto`, then `engine-v19`, then ggml
llama-bench b13368.

Method (bench-fair6 shape, new machine): Qwen3-0.6B Q4_K_M
(`ac2d9771…d524a`, sha256-verified on the runner), pp128 + gen128,
t1 pinned `taskset -c 0`, 7 rounds order-rotated interleaved in one
Actions session, engines default `--kv f32 --prefill orig-drop
--chunk 64`, ggml `-p 128 -n 128 -r 1 -t 1 -ngl 0` (tg128 depth-0
vs engine decode ctx128–254, engine handicapped as in fair6).
Workflow: `.github/workflows/bench.yml` (workflow_dispatch only,
actions SHA-pinned, no secrets; compiler/model/ggml downloads
sha256-verified). Runner CPU + loadavg recorded; absolutes are
[GH Actions t1] only, paired ratios within the session are the
claim. Do NOT compare absolutes to bench-fair6 [VM t1] (kvauto
65.75/30.55, v19 65.84/29.41, ggml 120.17/39.50, paired kvauto/ggml
0.5382/0.7734); ratio-vs-ggml movement may be noted with the
machine caveat.

## Hypotheses

Written before any bench-actions run (CLAUDE rule 12), 2026-12-28
08:1x IST, committed in the PR that adds the workflow, before the
first dispatch:

- H1 identity [GH Actions t1]: decode2, kvauto and v19 pp128/gen128
  gen_sha all `6f9867799d6f`, Paris prompt answers Paris on all
  three. Why: all three pinned so in their READMEs / s660 verify;
  default f32 is the bit-identical path.
- H2 decode2 vs kvauto [GH Actions t1]: paired decode ratio
  1.02–1.10, paired pp ratio 0.96–1.01. Why: s457 quiet [VM t1]
  dec 1.0639x / pp 0.9825x; kernel slice-hoist should transfer
  across x86-64 CPUs, magnitude may move with cache/ISA.
- H3 kvauto vs v19 [GH Actions t1]: paired pp and decode ratios
  within 0.97–1.03. Why: bench-fair6 [VM t1] 0.9952/0.9958; kvauto
  default adds no numerics or hot-path work.
- H4 vs ggml [GH Actions t1]: decode2/ggml paired pp 0.48–0.60,
  decode 0.72–0.88; kvauto/ggml decode slightly below decode2's.
  Why: fair6 kvauto/ggml 0.5382/0.7734 [VM t1], decode2 decode
  +6.4% paired [VM t1] on top; no matmat kernel win landed since.
  Runner ISA is the swing factor: an AVX-512 ggml backend (zen4)
  vs AVX2-only (haswell) moves the ratio class.
- H5 absolutes [GH Actions t1]: engines pp 40–90 / decode 20–45
  tok/s, ggml pp 80–160 / tg 30–55 tok/s. Why: hosted runner CPU
  unknown (Xeon/EPYC class), single thread; wide range on purpose —
  absolutes are not the claim, paired ratios are.
- H6 load [GH Actions t1]: loadavg 1m < 2.0 at bench start (dedicated
  VM, other tenants are other VMs); if ≥2.0, quote paired ratios
  only and say so.

## Hypotheses checked

Pending first dispatch; filled in with the Actions run URL after.
