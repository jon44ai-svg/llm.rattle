# Night summary — 2027-01-01 (s879, refreshed s883)

Scope: merged READMEs + `.kanban/` only, no new bench ($0). Snapshot
is `origin/main` at `ef02c66` (PR #545, s882 board cleanup; s879
original was `f87be37`/PR #539). Rows still `doing` in unmerged
branches (s871, s874, s877, s880, s881) are not counted as results;
s882's cleanup merged but its own row still reads `doing` (claim line
last) — board artefact, flagged not fixed here. Board at snapshot:
764 done / 90 todo / 14 doing / 13 blocked (881 rows, pre-s883).
Shipped engine stays **engine-v20-residue**, default
`gen_sha 6f9867799d6f`; nothing was promoted and no default flipped.
Most ratios are paired medians **[VM EPYC-9D25 t1, contended]** —
direction/gate evidence, not quotable absolutes, never compared
across machines. Keep gate throughout: paired ≥1.02 + exactness/KL
declared, else kill-record.

## What worked (keep / flag / spike-pass)

- **Exact prefill, no 32-pad (s856/s867/s868)** — strongest clean win.
  `--smallt exact` (default still pad) bitwise-exact every n=1..128;
  e2e paired n33 **1.82x**, n48 1.27x, n65 1.38x, n100 1.25x;
  n=1 9.42x, weakest TU n31 1.107x. Caveat: n127 TU 0.987x
  (rung guard = s871, in flight). Evidence `exactall-s868/`,
  `smalltbench-s867/`. **Jo decision: flip default?**
- **R4 decode layout (s746/s854/s870)** — interleaved stream is the
  mechanism: micro Q4 1.13–1.19x, Q6 head 1.26x; integrated
  `RATTLE_R4=1` GEN=256 decode **1.084x** [9/9 >1.02], exact, but
  pp 0.93–0.98x, load ~1.5x, RSS ~2x. `RATTLE_R4=lazy` fixes the
  memory (bytes = off, rss_end 0.536x eager, pp 0.991x); its decode
  median 0.991x was steal-skewed (quieter rounds 1.055–1.100x,
  eager 1.117x same session) — **quiet rerun owed before any
  promotion call**. `perf-r4int-s848/`, `r4lazy-s870/`.
- **ymm VNNI tier + per-regime pick (s752/s857)** — foreign-C
  UNPROVED, opt-in: ymm/off pp 1.587x dec 1.444x; regime
  (decode ymm, prefill zmm) dec **1.037x**, pp 1.002x vs zmm-auto,
  exact. Owed: real AVX-VNNI-no-AVX512 host. `regime-tier-s857/`.
- **Integer attention chain (s869/s872/s875)** — spike only:
  repacked-K int-QK + vector-exp vs f32+vexp **1.93–2.20x** attn
  ctx2048, KL mean 2.9e-05. Fence: scalar K-write 1.2–1.7 ms/token
  fails; vectorized quantize (~147 µs) required before an engine
  opt-in row. Integer-V killed (neutral atop vexp). `intqeng-s875/`.
- **Prompt-lookup drafting (s774/s862/s865/s776)** — live
  `--pld` flag default-off, exact ids: jsonl/structured **1.72x**
  (alpha 0.906), code 1.000x, prose kill stands (~1.01 implied).
  Verify-pass cost is the wall (m4/m1 ~2.0–2.15x); k2 dominates k3
  on code but still <1 (s865). **Adaptive-k live (s873, PR #543):
  code adapt/off 1.0457x PASS ≥1.02, jsonl 1.7385x, exact ids/sha
  [VM EPYC-9D25 t1, ROUNDS=6]**; adapt/best-fixed still <1 (code
  0.9826, jsonl 0.9662), khist code 15/21/0/0, jsonl 0/11/0/25.
  Earlier adaptive-k sim (s776): +1.084x vs best fixed k on
  heterogeneous dwell, censoring trap documented. Integrating
  adaptive PLD into shipped residue flag = s880, in flight.
  EAGLE-3 (s769): exact Qwen3-0.6B head already exists on HF
  (112 MB, apache-2.0) — **Jo decision: approve download + alpha
  probe (gate alpha ≥0.60) before any training.**
- **Correctness fixes** — blocks>64 decode crash fixed (split-cols,
  bitwise, s859; census s858); GQA group>2 pair-blocking synthetic
  1.69x ctx2048 bitwise, real-model dec 1.003x, flag only (s784);
  Qwen4 RoPE pairing bug fixed (s736): teacher max|dlogprob|
  0.152 → **4.4e-05**, greedy 16/16 vs llama all-F32.
- **RAM (s686/s710)** — streamed TU build + auto guard: 0.6B auto
  HWM 868→716 MB, portable-only 477 MB, exact. Gate still open:
  1.7B/4B GGUF not on disk, no downloads taken.
- **Accounting** — roofline/BW/KV budget (s785/s750/s777): BW
  21.3–22.0 GB/s [VM EPYC-9D25 t1], 390.8 MB weights/token, f32 KV
  229376 B/ctx-token; q8 KV ceiling vs f32 2.08x/2.55x/3.31x at
  ctx 4k/8k/32k (ceiling, not achieved — see kills).
- **Notebook (s876)** — Colab FLAG_ARMS for smallt/R4/regime/kv-q8,
  PLD copy-only documented; static checks pass, not run on Colab.
- **Archive + board hygiene (s878/s882)** — rule-13 archive of 6
  done-row spike dirs (92 files, pure renames, manifest
  `archive/manifests/s878.*`); s882 re-closed 34 stale jewel
  `doing` rows append-only with merged-PR evidence (PR #545).
  No code/engine change either row.

## Qwen4 (Quill lane)

Candidate Paris PASS on real 35B-A3B **[runpod-cpu3g-16
EPYC 9655P]**; C1–C4 implemented; final pod: MMLU 0.54 vs ggml
0.56 (n50), pp ratio 0.267x / tg 0.349x [t8] — decode is the gap,
north star not claimed. Upstream-wipe vendoring landed (s743,
sha-pinned release assets). C5–C10 local legs done (tokenizer/KL/
determinism, long-ctx synthetic, IQ dequant bitwise, serving,
Q8_0 block-dot PROVED); every pod leg parked behind Jo cap calls
(~$0.30–1.50 each, listed on s848–s853). Two failed pods
(container-start, upstream-empty) cost ~$0.10 total, deletion
verified, hypotheses honestly untested then rerun.

## What didn't work (kill-records, do not retry as-is)

| Lever | Result [VM EPYC-9D25 t1 unless noted] |
|---|---|
| w+128 bias seed (s748) | pp 1.007x dec 0.977x <1.02 |
| Prefill loop-swap repack (s751) | pp pooled 0.986x; not weight-stream bound |
| Multi-row accumulators, no repack (s755) | byte-weighted 0.977x; layout is the mechanism |
| int7 activations (s757) / XOR 0x88 (s760) | ~1.00x + exactness fails / 0.88–0.96x |
| Online-softmax attn (s781) / FA pack (s783) | 0.87x/0.82x ctx512/2048; 0.84–1.01x |
| q8 KV speed (s778) | ctx2048 **0.666x** — dequant beats byte saving; quality fine (ppl 20.98 vs f32 23.27, 315 tok), capacity mode only. Residual-r32 improves KL (0.454x q8, s866), not speed. Sink-f16 exemption hurts (s780) |
| Prefetch integrate (s863) | 0.962x e2e (spike was 1.064x, s753) |
| Tiled prefill e2e (s864) | 0.803x, HWM worse — spike 1.05x + RSS 0.563x (s855) did not transfer |
| Suffix drafter prose (s775) | est. max 1.006x <1.02 |
| Requant ternary (s851) | KL 1.546, killed |

Inconclusive, not killed: KV-f16 cheap guard (s716, micro
1.03–1.11x, engine A/A 0.68 contended; quiet rerun + Jo
cvtph/guardless call owed).

## Decisions for Jo

1. Flip `--smallt exact` default (s868 gate PASS, s871 guard first)?
2. R4: quiet decode rerun, then lazy-as-default vs opt-in only?
3. Regime tier as auto default on ymm-capable hosts?
4. PLD adaptive (s873 code PASS): default-on structured/jsonl, opt-in, or wait for s880 shipped-flag integration?
5. int-QK+vexp engine opt-in row (needs vectorized K-write)?
6. EAGLE-3 head 112 MB download + alpha probe?
7. Qwen4 C5–C10 pod caps; 1.7B/4B GGUF download for s686/s710 gate?

## Appendix — s862–s882 labelled results (s883 refresh)

All ratios paired medians **[VM EPYC-9D25 t1, contended]** unless
noted; exact = gen_sha/ids identical to shipped `6f9867799d6f`.
`doing` = in flight, no result claimed. No promotion/default flip
in any row; flags default-off where present.

| Row | Status | Result |
|---|---|---|
| s862 PLD k3 flag | done | jsonl **1.7234x** α.906 PASS; code 0.9999 α.324; prose ~1.01 kill; exact; m4/m1 2.0–2.15 |
| s863 prefetch integrate | done KILL | decode 0.9617x <1.02; exact 18/18; reverted |
| s864 tiled prefill e2e | done FAIL | pp 0.8033x, HWM 1103 vs 868 MB; exact, TU 20/20 bitwise |
| s865 PLD k2 vs k3 | done FAIL | code k2/off 0.9739, k3/off 0.9412; jsonl k2 1.4867, k3 1.6909; exact |
| s866 q8+residual r32 | done spike | KL 0.0116 vs q8 0.0257 (0.454x), f16 0.0139; decode emu 0.950x; capacity only |
| s867 smallt exact bench | done PASS | n=1..128 bitwise; weakest n31 1.107x; n1 9.42x; A/A n≥33 1.004 |
| s868 exact-all `--smallt exact` | done KEEP | n33 1.8155 / n48 1.2685 / n65 1.3775 / n100 1.2508; ids 28/28 exact |
| s869 int-QK spike | done PASS | full-attn ctx2048 1.07–1.21x vs dequant-q8; KL mean 1.4e-05; 3.67M dots exact |
| s870 R4 lazy | done, rerun owed | pp 0.9908, RSS/bytes =off (eager 2x), exact; decode 0.9911 steal-skewed, quieter 1.055–1.100 |
| s871 smallt rung guard | doing | pad-waste ≥8 guard; no result yet |
| s872 vexp + int-V | done PASS/KILL | vexp attn ctx2048 **1.95x**, KL mean 2e-9; int-V neutral atop vexp, killed |
| s873 adaptive-k PLD | done PASS | code **1.0457x**, jsonl 1.7385x, exact [ROUNDS=6]; adapt/best-fixed <1 |
| s874 vexp engine flag | doing | ctx2048 gate; no result yet |
| s875 int-QK+vexp spike | done PASS | vs f32vexp **1.93–2.20x** ctx2048, KL 2.86e-05; scalar K-write 1.2–1.7 ms/tok fence |
| s876 notebook flags | done | FLAG_ARMS smallt/R4/regime/kv; check PASS 29 cells/35 specs; not run on Colab |
| s877 intQK+vexp+q8res engine | doing | e2e flag copy; no result yet |
| s878 rule-13 archive | done | 6 dirs / 92 files pure renames + manifest; no engine change |
| s879 night summary | done | this doc at `f87be37`; no bench/promotion |
| s880 PLD adaptive → shipped flag | doing | integration; no result yet |
| s881 gen_sha 78028ad vs 6f98677 | doing | investigation; no verdict yet — shipped pin unchanged |
| s882 board cleanup | merged PR #545 | 34 stale jewel `doing` re-closed append-only; own row still `doing` (artefact) |
