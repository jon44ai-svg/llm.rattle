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

First dispatch: run 52238223158
(https://github.com/jon44ai-svg/llm.rattle/actions/runs/52238223158)
on main `3297af3` (PR #290 merged, CI green), success, artifact
`s454-bench-52238223158-1`. Runner [GH Actions t1]: AMD EPYC 9V45
96-Core, avx2+avx512f+avx512_vnni+avx_vnni, nproc 4, pinned cpu 0,
7 rounds, loadavg 0.44 -> 1.00 (1m). Medians pp128/decode tok/s:
decode2 118.34/49.60, kvauto 118.40/44.15, v19 117.06/43.48,
ggml 247.80/64.54. Paired-median ratios: decode2/ggml pp 0.4776
dec 0.7663; kvauto/ggml 0.4780/0.6831; v19/ggml 0.4731/0.6738;
decode2/kvauto pp 1.0025 dec 1.1218; kvauto/v19 1.0121/1.0185.
Identity gates PASS (run exit 0: Paris on all three engines,
every engine run gen_sha `6f9867799d6f`; full summary in the
artifact — GitHub kept only the first 10 notice annotations, so
ratio/gate lines are recomputed from the annotated per-round
values and the exit code; notices are compact key lines from now
on). North star NOT reached [GH Actions t1]: ggml leads decode2
~2.09x pp / ~1.30x decode (paired-median inverse).

| # | predicted | measured [GH Actions t1] | verdict | changes |
|---|---|---|---|---|
| H1 | gen_sha 6f9867799d6f all, Paris | gates PASS, exit 0 | held | identity quotable on Actions too |
| H2 | decode2/kvauto dec 1.02-1.10, pp 0.96-1.01 | dec 1.1218, pp 1.0025 | dec failed (high), pp held | slice-hoist worth more on Zen5/AVX-512 runner than [VM t1] 1.0639; pp cost gone here |
| H3 | kvauto/v19 0.97-1.03 both | pp 1.0121, dec 1.0185 | held | kvauto default still ~free |
| H4 | decode2/ggml pp 0.48-0.60, dec 0.72-0.88 | pp 0.4776, dec 0.7663 | pp failed (just below), dec held | ggml AVX-512 backend on this runner widens pp gap vs [VM t1] 0.5382 (machine caveat); dec ratio ~fair6 class 0.7734 for kvauto->decode2 now 0.7663 |
| H5 | engines pp 40-90 dec 20-45, ggml pp 80-160 tg 30-55 | engines pp ~117-118 dec 43-50, ggml 247.80/64.54 | failed (high) | hosted runner is much faster per core than VM; absolutes never quotable across machines, as stated |
| H6 | loadavg 1m < 2.0 | 0.44 start, 1.00 end | held | absolutes clean for this machine; paired ratios still the claim |

## s416 candidate slot + sanitizer gate

Jon approved foreign-C VNNI integration 2026-12-28 (decode +
prefill). The bench workflow takes a parameterised candidate arm:
dispatch inputs `candidate_dir` (default shipped
`engine-v20-vnni` since s416 promotion 2026-12-28, so a default
dispatch benches shipped vs decode2/kvauto/v19/ggml),
`candidate_label`
(default `vnni`), `candidate_args` (default `--vnni auto`, appended to
bench + Paris runs), `candidate_simplify_max` (default 1). Build
convention: `$candidate_dir/build-actions.sh` if present (env
`CANDIDATE_OUT`, `CANDIDATE_DIR`, `RATTLE_ROOT`; foreign-TU linking
lives there), else Rattle-build `$candidate_dir/engine.rt` like the
other arms. Candidate is gated identically: Paris + gen_sha
`6f9867799d6f` every round or the run exits 4, numbers unquotable.
Ratios add candidate/ggml, candidate/decode2, candidate/kvauto
(paired, same session only).

CI gate: job `vnni-asan` builds `perf-vnni-decode/{bench.c,
vnni_decode.c}` with ASan+UBSan (`-fno-sanitize-recover=all`) and
runs `--exact-only` (oracle bitwise + boundary rejects); SKIP-clean
(exit 0) on runners without AVX512-VNNI. Prefill TU joins when
extracted with its own exact harness. Tested, not proved.

### Hypotheses template (fill BEFORE dispatch, rule 12)

Copy, fill every bracket, commit before dispatching; never edit
after results exist — add `## Hypotheses checked` instead.

- H1 identity [GH Actions t1]: candidate `<dir>` + args `<args>`
  gen_sha `6f9867799d6f` all rounds, Paris correct. Why: `<exactness
  evidence: oracle/ASan/gen_sha pins>`.
- H2 candidate vs shipped [GH Actions t1]: paired decode
  `<lo>–<hi>`, paired pp `<lo>–<hi>`. Why: `<prior priced number +
  label, e.g. matvec 1.45x quiet [VM t1], step ceiling 0.74>`.
- H3 candidate vs ggml [GH Actions t1]: paired pp `<lo>–<hi>`,
  decode `<lo>–<hi>` (parity = 1.00). Why: `<last same-machine
  ratio + H2 arithmetic>`.
- H4 load/ISA [GH Actions t1]: loadavg 1m `<bound>`; runner
  avx512_vnni `<present/absent — if absent candidate must fall
  back bit-identical, ratio ~1.00>`.

### s416 vnni dispatch hypotheses (filled before dispatch, rule 12)

Candidate `engine-v20-vnni`, args `--vnni auto`, main `fba618d`.
Prior: wired prefill+decode identity PASS, paired pp 2.267 /
dec 1.223 vs shipped [VM t1 contended]; decode matvec 1.45x
quiet [VM t1], prefill B16 dot-loop 3.175x quiet [VM t1];
s454 [GH Actions t1] decode2/ggml pp 0.4776 dec 0.7663.

- H identity exact [GH Actions t1]: candidate gen_sha
  `6f9867799d6f` all rounds, Paris correct.
- H candidate/ggml [GH Actions t1]: paired pp 0.85-1.10,
  paired dec 0.90-1.05.
- H candidate/decode2 [GH Actions t1]: paired pp 1.8-2.4,
  paired dec 1.15-1.30.

#### s416 vnni hypotheses checked

Run 52243628725
(https://github.com/jon44ai-svg/llm.rattle/actions/runs/52243628725)
success on main `0d3e538` (PR #298 hypotheses merged CI green).
[GH Actions t1] AMD EPYC 9V45, pinned cpu 0, 7 rounds, loadavg
1.44 -> 1.18. Medians pp/dec tok/s: vnni 166.62/33.83,
decode2 92.12/40.41, kvauto 93.14/34.62, v19 91.27/34.14,
ggml 193.20/51.59. Paired ratios vs ggml: vnni pp 0.8584
dec 0.6512; decode2 0.4749/0.7756. Vs kvauto: vnni pp 1.7834
dec 0.9712. Identity PASS: gen_sha `6f9867799d6f`, Paris all.
Verdicts: identity held; candidate/ggml pp held (0.8584 in
0.85-1.10), dec FAILED (0.6512 vs 0.90-1.05); candidate/
decode2 pp ~1.81 median-ratio held, dec ~0.84 FAILED vs
1.15-1.30 — prefill VNNI lands, decode VNNI does not transfer
to this runner as wired. No promotion; s416 stays doing.

### s416 measured-dispatch rerun hypotheses (filled before dispatch, rule 12)

Candidate `engine-v20-vnni`, label `vnni-auto`, args `--vnni auto`,
main `92cf9ba` (measured dispatch auto|off|prefill|decode|all).
Prior: run 52243628725 vnni pp 166.62/dec 33.83, paired vs ggml
0.8584/0.6512 [GH Actions t1]; decode VNNI did not transfer to
this runner, prefill did.

- H identity exact [GH Actions t1]: gen_sha `6f9867799d6f` all
  rounds, Paris correct.
- H dispatch choice [GH Actions t1]: `--vnni auto` picks portable
  decode on Actions (measured regime split), VNNI prefill retained.
- H candidate/ggml [GH Actions t1]: paired pp 0.80-0.95,
  paired dec 0.72-0.85.
- H candidate/decode2 [GH Actions t1]: paired pp 1.6-2.0,
  paired dec 0.95-1.05.

#### s416 measured-dispatch rerun hypotheses checked

Run 52248069045
(https://github.com/jon44ai-svg/llm.rattle/actions/runs/52248069045)
success on main `26768b0` (PR #302 hypotheses merged CI green).
[GH Actions t1] Intel Xeon 6975P-C (different runner than prior
EPYC 9V45), pinned cpu 0, 7 rounds, loadavg 0.74 -> 1.00.
Medians pp/dec tok/s: vnni-auto 170.54/23.68, decode2
77.02/21.76, kvauto 77.00/23.95, v19 76.73/23.97, ggml
255.48/21.50. Paired vs ggml: vnni-auto pp 0.6686 dec 1.097;
decode2 0.3015/1.0093. Vs kvauto: vnni-auto pp 2.2151 dec
0.9854 (candidate/decode2 pp ~2.21, dec ~1.09 by paired
composition). Identity PASS gen_sha `6f9867799d6f`, Paris all.
Verdicts: identity held; dispatch evidence consistent with
portable decode picked (dec 0.9854 vs kvauto portable, vs 0.84
class when VNNI decode forced prior run); candidate/ggml pp
FAILED low (0.6686 vs 0.80-0.95, ggml pp much faster this
runner), dec FAILED high (1.097 vs 0.72-0.85, ggml tg slow
this runner); candidate/decode2 pp/dec FAILED high. Runner
variance dominates ggml ratios; paired vs kvauto is the claim:
pp 2.2151, dec 0.9854. No promotion; s416 stays doing.
