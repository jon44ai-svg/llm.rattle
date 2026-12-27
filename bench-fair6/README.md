# bench-fair6 — 00:46 baseline bench (s455, Quill)

Sync first: stale `~/workspace/llm.rattle` synced to origin/main
`7882706` (PR #236) after preserving 19 differing/only-stale files
in `~/workspace/llm-rattle-stale-backup-20261228/` (sha256 manifest).
Bench target 00:46 IST 2026-12-28; actual start recorded in results.

Arms, all Qwen3-0.6B Q4_K_M (`ac2d9771…d524a`), pp128 + gen128,
t1, taskset -c 3, 5 rounds Latin-square interleaved, same session:
- A = `engine-v19-kvauto` @7882706, default `--kv f32`,
  `--prefill orig-drop --chunk 64` (fair5 orig mode, fastest prefill).
- B = `engine-v19` @7882706 (pre-kvauto combined candidate: v17 +
  i16fix/fusedrope/argmax/simdquant), `--prefill orig-drop --chunk 64`.
- C = ggml llama-bench b13368, `-p 128 -n 128 -r 1 -t 1 -ngl 0`
  (CPU backend; tg128 depth-0 vs engine decode ctx128–254, engine
  handicapped as in fair5).

## Hypotheses

Written before any bench-fair6 run (Jon rule 12, reinforced 00:45 IST):
- H1 identity [VM t1]: A and B pp128/gen128 gen_sha both
  `6f9867799d6f`, Paris prompt answers Paris. Why: both pinned so
  in their READMEs; A default f32 is bit-identical path.
- H2 A speed [VM t1]: pp128 58–74 tok/s, decode 26–33 tok/s.
  Why: fair5 v17orig 64.39/28.45 [VM t1]; v18/v19 transforms are
  ≤~2% each, VM steal moves absolutes.
- H3 A vs B [VM t1]: paired pp and decode ratios within 0.97–1.03.
  Why: kvauto default adds no numerics; extra A-stack transforms
  (topk/guards/shapepolicy) are not hot-path matmat wins.
- H4 ggml [VM t1]: pp128 100–135 tok/s, tg128 33–43 tok/s.
  Why: fair5 122.01/37.89 [VM t1], same pinned b13368.
- H5 ratios [VM t1]: A/ggml pp 0.47–0.60, decode 0.68–0.84
  (paired medians). Why: fair5 0.528/0.751; no matmat kernel win
  landed since that changes the gap class.
- H6 load [VM t1]: loadavg 1m < 2.0 at start; if ≥2.0, absolutes
  are steal-affected and only paired ratios are quoted.

## Hypotheses checked

Pending run.
