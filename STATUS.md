# STATUS — llm.rattle

## 2026-12-28 00:52 IST baseline bench (s455, Quill)

- Main at bench: `7882706` (PR #236). Stale `~/workspace/llm.rattle`
  synced to origin/main; 19 preserved files in
  `~/workspace/llm-rattle-stale-backup-20261228/` (sha256 manifest).
- Shipped engine: `engine-v19-kvauto`, default `--kv f32`,
  gen_sha `6f9867799d6f`, Paris correct.
- Bench `bench-fair6/` [VM t1] pp128/decode medians: A kvauto
  65.75/30.55, B engine-v19 65.84/29.41, C ggml b13368
  120.17/39.50 tok/s. Paired A/C 0.5382 pp / 0.7734 decode;
  A/B 0.9952 / 0.9958. Loadavg 1m 2.54→1.48 during rounds:
  quote paired ratios, absolutes steal-affected.
- Hypotheses pre-registered and checked in `bench-fair6/README.md`.
- Overnight shift continues to 07:30 IST wrap for Jewel (s454 08:00
  bench is Jewel's). Hard gates: no VNNI foreign-C, no Qwen
  3.5/3.8/4 downloads, no s155/s175/s196/s209, no promotion.

## 2026-12-28 01:35 IST decode2 candidate (s457)
`engine-v19-kvauto-decode2` paired vs shipped [VM t1] quiet:
decode **1.0639x**, prefill 0.9825x, gen_sha identical, Paris.
Promotion candidate — Jon's call, not shipped. `bench-decode2/`.
Wave1+2 landed/parked: see board (s407/s423 parked quiet gates,
s411 pp512 A/C 0.5227, s419 null, s424 prefix 4.97x contended,
s425 NO-GO curve, s430 KL 0.0498, s435 577/578, s449 26/26,
s452 RSS orig 873MiB vs repack 513MiB contended pp).
