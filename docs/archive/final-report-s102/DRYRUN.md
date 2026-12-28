# llm.rattle — DRY-RUN — not the final report; re-run at wrap

- Generated: 2026-12-28 dry-run (s102); git HEAD `4999ab6`
- Inputs (read-only): `STATUS.md`, `.kanban/items.jsonl` (last line per id wins), `bench-fair6/results.json`, `archive/bench-decode2/results.json` (numbers recomputed from runs).
- Shipped engine: `engine-v19-kvauto`, default `--kv f32`, gen_sha `6f9867799d6f` (per STATUS.md; verify at wrap).
- North star: Qwen faster than ggml on comparable hardware — see paired A/C below; not reached unless paired > 1.0.

## Benchmarks [VM t1]

### bench-fair6 — shipped vs v19 vs ggml b13368

Qwen3-0.6B Q4_K_M, pp128 + gen128, 5 rounds Latin-square interleaved. A=kvauto (shipped), B=engine-v19, C=ggml (tg128 depth-0, engine handicapped ctx128–254).

| arm | pp128 tok/s [VM t1] | decode tok/s [VM t1] | runs |
|---|---|---|---|
| A_kvauto | 65.75 | 30.55 | 5 |
| B_v19 | 65.84 | 29.41 | 5 |
| C_ggml | 120.17 | 39.50 | 5 |

Paired per-round median ratios [VM t1]:
- A_kvauto/B_v19: pp 0.9952, decode 0.9958 (5 rounds)
- A_kvauto/C_ggml: pp 0.5382, decode 0.7734 (5 rounds)
- B_v19/C_ggml: pp 0.5408, decode 0.7767 (5 rounds)
- gen_sha (timed runs): `6f9867799d6f`; Paris verify: [True, True]
- loadavg 1m during runs [VM]: 1.48–2.54 — absolutes steal-affected, quote paired ratios
- meta: start 2026-12-28T00:50:09+02:00, main `7882706`

### archive/bench-decode2 — candidate, NOT shipped

`engine-v19-kvauto-decode2` vs shipped, pp128 + gen128, 5 rounds AB/BA. Promotion is Jon's call; this report never auto-promotes.

| arm | pp128 tok/s [VM t1] | decode tok/s [VM t1] | runs |
|---|---|---|---|
| decode2 | 66.43 | 33.74 | 5 |
| shipped | 67.80 | 31.90 | 5 |

Paired per-round median ratios [VM t1]:
- decode2/shipped: pp 0.9825, decode 1.0639 (5 rounds)
- gen_sha (timed runs): `6f9867799d6f`; Paris verify: [True, True]
- loadavg 1m during runs [VM]: 0.94–1.06 — quiet

## Board

- Counts: todo 23, doing 5, blocked 6, done 424; total 458 ids. Rule 7: no refill (todo > 10)

### doing (5)
- s99 (quill, quill/s99): Delete Gofile cache copies
- s100 (quill, quill/s100): Stop Colab runtime at end
- s101 (quill, quill/s101): Overnight log + kanban sync every 10 min
- s102 (quill, quill/s102): Final report 07:00 IST
- s103 (quill, quill/s103): Memory/topic file update with verdict

### blocked (6)
- s38 (claude, claude/kernels-q6k): Matvec Q4_K full matrix, threading decision
- s42 (claude, claude/kernels-q6k): RMSNorm proof/contract
- s155 (jewel, jewel/s155-embed): Embedding lookup Q6_K row dequant bench
- s175 (jewel, jewel/s175-proof-rmsnorm): Proof: RMSNorm contract
- s196 (jewel, jewel/s196-ci-notebook): CI notebook validation check
- s209 (jewel, jewel/s209-phone-pack): Phone bench pack Termux

### most recently updated done (15)

- s96 (2026-12-28T02:50:00+02:00): Colab token refresh procedure when expired
- s97 (2026-12-28T02:50:00+02:00): Runtime keep-alive / idle timeout handling
- s98 (2026-12-28T02:50:00+02:00): Cache re-export after green build
- s446 (2026-12-28T02:50:00+02:00): Unquotaed t4 t8 fair ggml bench
- s448 (2026-12-28T02:50:00+02:00): NEON SDOT engine path
- s407 (2026-12-28T02:40:00+02:00): Quiet lane16 prefill rerun with epilogue priced
- s423 (2026-12-28T02:40:00+02:00): SIMD kv_write copy
- s429 (2026-12-28T02:40:00+02:00): llama.cpp restore plus ppl logits greedy diffs
- s433 (2026-12-28T02:40:00+02:00): Fair ggml rebench after next kernel win
- s436 (2026-12-28T02:40:00+02:00): Restore Qwen3.5 hybrid layers for Qwen4
- s450 (2026-12-28T02:40:00+02:00): Sampler quiet absolute bench
- s458 (2026-12-28T02:40:00+02:00): Quiet loadmode pp128 rerun orig vs repack
- s106 (2026-12-28T02:35:00+02:00): Qwen3.5 GGUF loader/validate support
- s113 (2026-12-28T02:35:00+02:00): Qwen4 MoE expert matvec + top-k routing kernels
- s434 (2026-12-28T02:35:00+02:00): Colab notebook first real run

## STATUS.md (top sections, verbatim)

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
Promotion candidate — Jon's call, not shipped. `archive/bench-decode2/`.
Wave1+2 landed/parked: see board (s407/s423 parked quiet gates,
s411 pp512 A/C 0.5227, s419 null, s424 prefix 4.97x contended,
s425 NO-GO curve, s430 KL 0.0498, s435 577/578, s449 26/26,
s452 RSS orig 873MiB vs repack 513MiB contended pp).

## Hypotheses

Per-experiment `## Hypotheses` / `## Hypotheses checked` live in each bench/experiment README (CLAUDE rule 12); cite them here at wrap, do not rewrite them. s102 generator hypotheses: `docs/final-report-s102/README.md`.

## Decisions / next steps (human, fill at wrap)

- [ ] Verdict vs north star, in one line, [VM t1] paired ratios.
- [ ] Promotion decision (decode2 / other candidate): Jon's call.
- [ ] Wrap note for next agent + next bench owner/time.
- [ ] Hard gates still in force / lifted (name them).

## Warnings

- none
