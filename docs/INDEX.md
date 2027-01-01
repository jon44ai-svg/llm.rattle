# llm.rattle index — docs, engines, perf, benches (s225, s248, s258, s262, optstrict s288, shapepolicy s312, kvauto s324, final2 s348, final3 s360, threadpool s136, false-sharing s140, final4 s378, final5 s389, final6 s400/s401)

Snapshot: promotion s687 engine-v20-residue (2026-12-28 21:51 IST, Jon;
previous promotion s416 engine-v20-vnni 10:44 IST;
previous promotion s660 decode2 08:06 IST;
previous promotion s428 kvauto; lean waves 1–12 merged
s260–s403, board 371 done before refill s404+; quiet attempts
5/6/8 complete, 7 honest no-run; prefill B16 quiet s380–s382,
VNNI/EVEX s383–s385, CI pip/proof s386–s387+s398–s399).
Archive cleanup S0-S6 complete 2026-12-28: 35 live top-level dirs;
superseded experiment dirs in `../archive/`, superseded docs
generations in `archive/` (manifest `../archive/manifests/s6.md`).
This index names the live generation; archive links are history. This file is a map, not evidence:
each dir's own README/results are the record. Shipped engine is
**engine-v20-residue** (promoted 2026-12-28 s687, Jon;
foreign-C VNNI decode/prefill TUs UNPROVED, default `--vnni auto`
measured dispatch, `--vnni off` bit-identical; paired vs v20
pp 1.0446x / decode 1.0182x [GH Actions t1] s648, KL 0.0 vs
v20 s685; Qwen3-0.6B Q4_K_M, unproved `-O3`
build, default `--kv f32` greedy pp128/gen128
`gen_sha 6f9867799d6f`, opt-in `--kv auto` T=4096).
`engine-v20-vnni` (s416) is previous shipped/rollback;
`engine-v19-kvauto-decode2` (s660) before it;
`engine-v19-kvauto` (s428, Jon option B+) before it;
`engine-v17` earlier (see archive/ADOPTION-2026-12-27.md).

Bench discipline everywhere below: every number is labelled
machine+threads (`[VM t1]`, `[VM t2]`, …); afternoon runs were
under severe parallel-worker contention on this 4-vCPU VM, so
**paired same-round ratios are the claims, absolutes are not
quotable** unless a dir says sequential/quiet. Never compare
numbers across machines. Quiet paired benches (`../archive/bench-quiet/`)
[VM t1]: combine-strict dec 1.033 f32 / 0.991 f16 (s272),
optstrict-kvguard 1.033 / 0.954 (s296), kvauto 1.040
[1.008, 1.076] / 0.960 f16 (s332) — no f32 regression, short-ctx
f16 cost real; promotion executed s428 by Jon's B+ call.

## Start here

Live docs are in `docs/`; superseded generations moved to
`docs/archive/` in S6 (byte-identical, see manifest). Rows below
linking into `archive/` are historical evidence, not current gates.

| Doc | What it settles |
|---|---|
| [FINDINGS-2026-12-27.md](FINDINGS-2026-12-27.md) | Afternoon wins / nulls / blockers, wave by wave through wave 15 (s191+s215+s243) |
| [CPU-LLMS-IDEAS.md](CPU-LLMS-IDEAS.md) | s453 CPU-llms (Lemonbuds, Apache-2.0) idea log: 18 methods ranked vs prefill/decode gaps, dead-end marks, attribution/NOTICE checklist; no code ported |
| [DEAD-ENDS.md](DEAD-ENDS.md) | s431 dead-end registry: 20 closed levers with evidence dirs + reopen conditions; blocked/design/inconclusive items listed as not closed |
| [qwen4-support-plan.md](qwen4-support-plan.md) | s723 Qwen4 wave-1 plan/pricing: tiers A synthetic correctness / B real Paris (VM download vs remote RAM) / C paired bench / D proved+north-star, minute estimates Quill vs Jon, kill gates; s443 scenario-A numbers superseded by real geometry |
| [ADOPTION-2026-12-27.md](archive/ADOPTION-2026-12-27.md) | Archived adoption packet: decision executed (kvauto s428, decode2 s660, v20-vnni s416 shipped) |
| [RELEASE-v19-candidate.md](archive/RELEASE-v19-candidate.md) | Archived v19 candidate release notes, superseded by shipped engine-v20-vnni |
| [PROMOTION-DECISION.md](archive/PROMOTION-DECISION.md) / [PROMOTION-CHECKLIST.md](archive/PROMOTION-CHECKLIST.md) / [PROMOTION-EXECUTION.md](archive/PROMOTION-EXECUTION.md) | Archived promotion generations; promotions executed, shipped engine-v20-vnni, rollback decode2 |
| [NIGHT-2027-01-01-SUMMARY.md](NIGHT-2027-01-01-SUMMARY.md) | s879+s883 refresh: night 2027-01-01 tried/worked/didn't, s862-s882 labelled appendix, Jo decisions; no new bench, no promotion |
| [DECISIONS-JO-2027-01-01.md](DECISIONS-JO-2027-01-01.md) | s884: Jo decisions grill (smallt flip, R4, regime, PLD, intqk, EAGLE download, proved merge, balance) with recommended defaults; nothing executed, $0 |
| [HANDOFF-NIGHT-2027-01-01.md](HANDOFF-NIGHT-2027-01-01.md) | s886: final night handoff — main 85a17f0, PRs #463-#553, board 771/90/11/13, spend, blockers, Jo decisions, next queue; $0 |
| [KV-BUDGET-S777.md](KV-BUDGET-S777.md) | s777: KV bytes/token budget f32/f16/q8_0 at ctx 4k/8k/32k from s785 roofline; q8 ceiling 2.08x/2.55x/3.31x vs f32, accounting only, no engine change |
| [KV-AUTO-THRESHOLD.md](KV-AUTO-THRESHOLD.md) | `--kv auto` design: opt-in T=4096 recommended, default unchanged, Jon picks (s301; implemented s314) |
| [THREADPOOL-DESIGN.md](THREADPOOL-DESIGN.md) | s136 persistent-worker row-partition pool design for the v19 lineage: 1-thread fast path, job-kind/unit table, spin-then-park protocol, port plan + pre-registered bench hypotheses; design only, nothing integrated |
| [FALSE-SHARING-AUDIT.md](FALSE-SHARING-AUDIT.md) | s140 static audit: pool control lines (FS-1..FS-3), activation outputs (FS-4/5), scratch (FS-6), KV caches (FS-8), load-thread repack (FS-9); exact 64 B line arithmetic + fixes, no VM numbers |
| [VNNI-INTEGRATION.md](VNNI-INTEGRATION.md) | Foreign VNNI decode integration design (s337); trust decision Jon's, nothing integrated |
| [VNNI-PREFILL-DECODE-DISPATCH-FINAL.md](VNNI-PREFILL-DECODE-DISPATCH-FINAL.md) | VNNI prefill trust packet + decode final + EVEX/VEX dispatch probe (s383-s385); EVEX-VL exact, VEX SIGILL [VM t1], trust Jon's |
| [PREFILL-INTEGRATION.md](PREFILL-INTEGRATION.md) | Foreign VNNI prefill matmat integration design (s382, B=16 quiet 3.175x dot loop [VM t1]); trust decision Jon's, nothing integrated |
| [PROVED-CI-AUDIT.md](PROVED-CI-AUDIT.md) | Proved-crate CI audit: 5 crates staged/built/run, dispatch/schedule-only (s343) |
| [UPSTREAM-ASKS.md](UPSTREAM-ASKS.md) | Consolidated Open Rattle asks, ranked (s186) |
| [DISPATCH-FOREIGN-TRUST.md](DISPATCH-FOREIGN-TRUST.md) | Foreign-C dispatch/VNNI trust decision packet for Jon (s305); wait-upstream default |
| [DISPATCH-AUTOTUNE-ENGINE.md](DISPATCH-AUTOTUNE-ENGINE.md) | Engine wiring design for measured dispatch/autotune (s340); blocked on upstream surface or Jon trust call |
| [upstream/](upstream/README.md) | Six ready-to-file drafts + [FILING-PACKET.md](upstream/FILING-PACKET.md) order 01→06→03 (s212/s282/s338; nothing filed, Jon's call) |
| [PRODUCER-OBLIGATIONS.md](PRODUCER-OBLIGATIONS.md) | Proof-obligation discharge plan, assert-first (s197) |
| [GGUF-METADATA-AUDIT.md](GGUF-METADATA-AUDIT.md) | GGUF metadata validation: eps discharged, duplicates/overlap/optional-type/shape gaps + 106 probes (s236) |
| [AUDIT-SAMPLER-LOADER-TOKENIZER-2026-12-27.md](AUDIT-SAMPLER-LOADER-TOKENIZER-2026-12-27.md) | s374–s376 audit: sampler exact but no engine CI gate; loader check_fuzz ALL PASS, 21 flips unshipped; tokenizer compare ALL PASS, external golden open |
| [QUEUE-AUDIT.md](archive/QUEUE-AUDIT.md) / [QUEUE-BATCH2.md](archive/QUEUE-BATCH2.md) / [QUEUE-BATCH3.md](archive/QUEUE-BATCH3.md) / [QUEUE-BATCH4.md](archive/QUEUE-BATCH4.md) / [QUEUE-BATCH5.md](archive/QUEUE-BATCH5.md) / [QUEUE-BATCH6.md](archive/QUEUE-BATCH6.md) / [QUEUE-BATCH7.md](archive/QUEUE-BATCH7.md) / [QUEUE-FINAL.md](archive/QUEUE-FINAL.md) / [QUEUE-FINAL2.md](archive/QUEUE-FINAL2.md) / [QUEUE-FINAL3.md](archive/QUEUE-FINAL3.md) / [QUEUE-FINAL4.md](QUEUE-FINAL4.md) | Kanban audits + refill tiers; QUEUE-FINAL4 is latest live generation, older generations archived S6 |
| [DOCS-AUDIT-2026-12-27.md](archive/DOCS-AUDIT-2026-12-27.md) | Docs audit: 134/134 dirs indexed at s359, 0 broken links, stale quiet-gate rows fixed, doc debt listed; final6 s401: 136/136 dirs, 44/45 docs indexed (only INDEX self-omitted), duplicated header/DECODE rows deduped |
| [FINAL-GATES-2026-12-27.md](archive/FINAL-GATES-2026-12-27.md) | Final gates: CI inventory, proof-softmax full suite wired, notebook prep PASS, Colab still never run (s362–s364) |
| [RUN-SUMMARY-2026-12-27.md](archive/RUN-SUMMARY-2026-12-27.md) | Run summary: 120→359 done at lean11, wins/nulls, prefill B16 quiet, 7 decisions owed by Jon (s367, final2 s403) |
| [DECODE-ATTENTION-KV-AUDIT.md](DECODE-ATTENTION-KV-AUDIT.md) | s371–s373 audit: decode kernel-bound, top-k/VNNI priced not integrated; KV-f16 opt-in, per-row Q8 closed, B+ vs B owed |
| [CI-SPEED-AUDIT-2026-12-27.md](CI-SPEED-AUDIT-2026-12-27.md) | CI wall-clock audit: hypotheses + local step timings [VM t1], ranked no-weakening levers, no workflow change (s377) |
| [CI-PIP-CACHE-PROOF-PARALLEL.md](CI-PIP-CACHE-PROOF-PARALLEL.md) | Pip cache implemented both jobs, pins single-sourced (s386); pip saving not isolable [GH Actions], proof trigger met 25/25 + parallel proof job implemented (s398–s399) |
| [PROOF-HARNESS-AUDIT.md](PROOF-HARNESS-AUDIT.md) | Proof harnesses wired into CI (repack/softmax/rmsnorm/q8quant/f32), tested-not-proved labels honest (s353) |
| [QUEUE-HYGIENE.md](QUEUE-HYGIENE.md) | Duplicate/stale/archive retirement plan, status-lag fixes (s249) |
| [LLAMA-RESTORE.md](LLAMA-RESTORE.md) | Pinned llama.cpp restore pack unblocking s164/s165/s166 (s210) |
| [OVERNIGHT-2026-12-26.md](archive/OVERNIGHT-2026-12-26.md) | Overnight loop that produced the v2→v17 lineage |
| [CI-AUDIT-2026-12-27.md](archive/CI-AUDIT-2026-12-27.md) / [CI-AUDIT-FINAL2-2026-12-27.md](archive/CI-AUDIT-FINAL2-2026-12-27.md) / [CI-AUDIT-FINAL3-2026-12-27.md](CI-AUDIT-FINAL3-2026-12-27.md) (CI-AUDIT-FINAL3 is latest live generation; older archived S6) / [GITHUB-ACTIONS.md](GITHUB-ACTIONS.md) | CI/proof audit and Actions setup |
| [`../CLAUDE.md`](../CLAUDE.md) | Repo rules: claim before working, bench labelling, notebook rule 11 |
| [`../notebooks/`](../notebooks/README.md) | Colab bench notebook, 34 candidate specs incl. kvauto default/`-auto`/`-f16` + shapepolicy + optstrict-kvguard + combine-strict `--kv` modes (s323); not yet run in Colab |
| [`../.kanban/`](../.kanban/items.jsonl) | Task board: append-only `items.jsonl` (last line per id wins) + `events.jsonl` |
| [`../archive/handoffs/`](../archive/handoffs/handoff-commandcode-2026-12-27.md) | Session handoff notes (commandcode 2026-12-27: board state, open lane, tooling gotchas) |

Adoption/promotion history is archived (`archive/ADOPTION-2026-12-27.md`,
`archive/PROMOTION-DECISION.md`): kvauto promoted s428, decode2 s660,
engine-v20-residue shipped s687, rollback engine-v20-vnni. `--kv auto` opt-in
T=4096, default f32; per-row Q8 KV closed (s203), kchan128
bytes-only (s216).

## Engine lineage (shipped path)

Sequential snapshots; shipped is engine-v20-residue, rollback engine-v20-vnni, v17 anchor. v16 is HOLD.

| Dir | Step |
|---|---|
| `../engine-synth/`, `../archive/engine-real/` | GGUF→greedy end-to-end; Qwen3-0.6B answering in Rattle |
| `../archive/engine-intdot/`, `../archive/engine-repack/` | Integer-dot and repacked-layout engine experiments |
| `../archive/engine-prefill/` | Chunked batched prefill in-engine |
| `../archive/engine-threaded/`, `../archive/engine-threaded2/` | Threading; v12 + persistent pool, row-groups/tiles |
| `../archive/engine-v2/`, `../archive/engine-v3/`, `../archive/engine-v4/`, `../archive/engine-v5/`, `../archive/engine-v6/`, `../archive/engine-v7/`, `../archive/engine-v8/`, `../archive/engine-v9/`, `../archive/engine-v10/`, `../archive/engine-v11/`, `../archive/engine-v12/`, `../archive/engine-v13/`, `../archive/engine-v14/`, `../archive/engine-v15/` | Kernel/prefill iterations (n4 tile, SIMD attention, Q4/Q6 decode+prefill kernels, repack slices); see each README |
| `../archive/engine-v16/` | v15 + Q4 decode slice-meta16-u8 — HOLD, not shipped |
| [`../engine-v17/`](../engine-v17/README.md) | Previous shipped (rollback). v15 + decode GQA pair_fused + think-token mask fix |

## v18 candidates (one transform each, none promoted)

Each is an anchor transform from v17 with its own gates; "identical"
means greedy/seeded ids and `gen_sha 6f9867799d6f` unchanged.

| Dir | Task | Verdict |
|---|---|---|
| `../archive/engine-v18-topk/` | s182 threshold-select top-k | **Win.** Seeded identical; temp decode paired ~1.7–2.1× [VM t1 contended] |
| `../archive/engine-v18-i16fix/` | s181 i16 reduce wrap | **Correctness fix.** Wrap reachable in v17 (60960→−4576); exact fix, identical |
| `../archive/engine-v18-fusedrope/` | s146 fused RoPE+QK-norm+KV | Candidate, identical, smaller; speed unproven (ceiling ~1.6% pp / 1.0% dec) |
| `../archive/engine-v18-argmax/` | s153 fused greedy argmax | Identical; ceiling ~0.2% decode. Caveat: breaks `--score` unless disabled there (s192) |
| `../archive/engine-v18-simdquant/` | s183 SIMD quantize_block | Identical; micro 1.11× vs Rattle scalar [VM t1]; blocked on upstream vector cast |
| `../archive/engine-v18-kvf16/` | s149 f16 KV storage | Numerics changed (gen_sha differs); half KV bytes; quality gate FLAG-pass (s188/s204); flag, default off |
| `../archive/engine-v18-parload/` | s202 parallel load | Identical at load-threads 1/2/4; warm load paired 0.40× t2 / 0.44× t4; t1 concat ~+10% (load path superseded by parload2) |
| `../archive/engine-v18-parload2/` | s229 disjoint-slice parload | Identical; no t1 penalty (paired 0.888 median, read as neutral), t2 0.450× / t4 0.376× contended; re-stacked into v19 (s246/s251/s252) |
| `../archive/engine-v18-kvflag/` | s228 runtime `--kv f32|f16` | Default bit-identical; f16 exactly s149 numerics; dual storage, only selected pair allocated; `--kv auto` designed, not implemented |
| `../archive/engine-v18-guards/` | s208 P0 extreme guards | Identical normal inputs; 13/13 guard cases reject loudly; cost unmeasured |
| `../archive/engine-v18-ppl/` | s83 `--score` NLL | Tooling; Gettysburg ppl 23.2243 [VM t1]; identical without flag |
| `../archive/engine-v18-fusedgateup/` | s144 fused gate+up | Experiment; identical, no measurable gain, not default |
| `../archive/engine-v18-fusedswiglu/` | s147 fused SwiGLU+quantize | **Do not ship.** Identical but destroys autovectorization (0.65–0.79×) |
| `../archive/engine-v18-ggufstrict/` | s240 duplicate/overlap GGUF reject | Identical valid model; exactly six s236 gap probes flip to reject; fuzz counts unchanged |

## v19 stacks (combined candidates)

| Dir | Stack | Verdict |
|---|---|---|
| `../archive/engine-v19/` | s184 i16fix+fusedrope+argmax+simdquant | Identical; redundant if full-kvflag promotes |
| [`../archive/engine-v19-topk/`](https://github.com/jon44ai-svg/llm.rattle-results/blob/main/archive/engine-v19-topk/README.md) | s189 five transforms + topk | Bit-identical stack; temp paired 1.667× contended; superseded as candidate by full-kvflag |
| `../archive/engine-v19-kvf16/` | s192 v19-topk + kvf16 | Numerics changed, ppl 21.9530 exact; flag-gated as kvf16 |
| `../archive/engine-v19-guards/` | s217 v19-topk + guards | Identical, 13/13 guard cases; priced inside combine/optstrict/kvauto quiet runs (s272/s296/s332) |
| `../archive/engine-v19-parload/` | s218 v19-topk + parload | Identical load-threads 1/2/4; load paired 0.69× t2 / 0.60× t4 contended |
| `../archive/engine-v19-full/` | s222 topk + parload + guards | Every bit-identical component in one dir; gen_sha identical load-threads 1/2/4, guards 13/13; superseded stack, priced via successors' quiet runs |
| [`../archive/engine-v19-full-kvflag/`](https://github.com/jon44ai-svg/llm.rattle-results/blob/main/archive/engine-v19-full-kvflag/README.md) | s234 full + `--kv f32|f16` | **Promotion-shaped candidate.** Default bit-identical, f16 exactly kvf16 numerics, transforms 21/21; superseded by combine-strict/optstrict/kvauto, all quiet-priced [VM t1] |
| `../archive/engine-v19-ppl/` | s224 v19-topk + `--score` | Score lines byte-identical to v17 (ppl 23.2243); closes ppl leg of adoption gate |
| `../archive/engine-v19-full-kvflag-parload2/` | s246 full-kvflag on parload2 | Exact both modes load-threads 1/2/4; t1 concat gone; supersedes s234 |
| `../archive/engine-v19-full-kvflag-score/` | s247 full-kvflag + `--score` | Score 315/315 lines byte-identical both modes (ppl 23.2243 / 21.9530) |
| `../archive/engine-v19-full-kvflag-parload2-strict/` | s251 s246 + GGUF-strict | Exact both modes; six gap probes flip; transforms 25/25; parallel final form |
| `../archive/engine-v19-full-combine/` | s252 parload2+kvflag+`--score` | Exact both modes, score byte-identical, guards 13/13; superseded by s255 |
| [`../archive/engine-v19-full-combine-strict/`](../archive/engine-v19-full-combine-strict/README.md) | s255 s252 + GGUF-strict | Final candidate; quiet paired dec 1.033 f32 / 0.991 f16 [VM t1] (s272), promotion Jon's call |
| [`../archive/engine-v19-optstrict-kvguard/`](https://github.com/jon44ai-svg/llm.rattle-results/blob/main/archive/engine-v19-optstrict-kvguard/README.md) | s276+s277 s255 + opt_* strict + kv16 inf/NaN guard | Exact both modes, 17 probe flips, transforms 28/28; quiet dec 1.033 f32 / 0.954 f16 [VM t1] (s296) |
| [`../archive/engine-v19-shapepolicy/`](../archive/engine-v19-shapepolicy/README.md) | s299 optstrict-kvguard + Q4_K/Q6_K `ne0 % 256` shape policy | Exact both modes load-threads 1/2/4, 21 probe flips, score byte-identical; load-time check only, no speed claim; not promoted |
| [`../engine-v19-kvauto/`](../engine-v19-kvauto/README.md) | s314 shapepolicy + opt-in `--kv auto` T=4096 (s301 B) | Exact boundary cap4095/4096/4097 tiny probe, real auto == f32 pin; default f32 unchanged; shipped 2026-12-28 s428 (B+), previous shipped/rollback since s660 |
| [`../engine-v19-kvauto-decode2/`](../engine-v19-kvauto-decode2/README.md) | s413/s414 kvauto + Q4 slice-hoist/u8 + Q6 slice-hoist/k-unroll4 | Kernel-only, gen_sha identical, Paris; quiet paired decode 1.0639x / pp 0.9825x vs kvauto [VM t1] s457; shipped 2026-12-28 s660 (Jon), previous shipped/rollback since s416 |
| [`../engine-v20-vnni/`](../engine-v20-vnni/README.md) | s416 decode2 + foreign-C VNNI decode/prefill TUs (UNPROVED) | `--vnni auto` default measured dispatch, off bit-identical, gen_sha identical, Paris; paired vs kvauto pp 2.2151x / dec 0.9854x [GH Actions t1]; shipped 2026-12-28 s416 (Jon), rollback since s687 |
| [`../engine-v20-residue/`](../engine-v20-residue/README.md) | s678 prefilldiet+decodeglue on v20 | paired vs v20 pp 1.0446x / dec 1.0182x [GH Actions t1] s648; KL 0.0 bitwise vs v20 s685; **shipped 2026-12-28 s687 (Jon)** |

## Perf experiments

Grouped by question. Nulls and negatives are results: they close
levers. Design-only dirs contain no measurements of the target.

### Kernels, dispatch, roofline

| Dir | Finding |
|---|---|
| `../archive/perf-roofline/` | s118: decode kernel-bound, not DRAM-bound (triad 38.10 GB/s [VM t1]) |
| `../archive/perf-dispatch/` | s133: per-machine measured dispatch; AVX512-VNNI ~0.47× streaming here [VM t1] |
| `../archive/perf-autotune/` | s199: autotune prototype, 10/10 picks decode VNNI-256 / prefill AVX512 [VM t1] |
| `../archive/perf-dispatch-integrate/` | s230: dispatch library, 5/5 auto picks VNNI-256/AVX512 [VM t1]; engine wiring blocked on upstream CPUID/asm surface or foreign-C trust call |
| `../archive/perf-q8quant/` | s120: SIMD Q8 quantizer identical to scalar, ~2.5× micro [VM t1] |
| `../archive/perf-decode2/`, `../archive/perf-decode-next/`, `../archive/perf-decode-q6/` | Q4/Q6 decode kernel iterations feeding v7–v15 |
| `../archive/perf-intdot/` | Integer Q8×Q4/Q6 matvec prototype |
| `../archive/perf-prefill/`, `../archive/perf-prefill2/`, `../archive/perf-prefill3/`, `../archive/perf-prefill4/`, `../archive/perf-next/` | Batched prefill matmat prototypes; perf-prefill4 (s368–s382, s392–s397): foreign VNNI token-blocked, exact, B=16 quiet dot-loop 3.175× [VM t1]; unpack noise, naive row-major epilogue dead (6.4–8.5× dot time), lane=row epilogue 1.30–1.53× dot ceiling / 5.9× vs foreign per-token [VM t1 contended]; tails exact + padded remainder {3,5,6,7}, small-T threshold T≥4, dispatch.h selector, EVEX-VL probe finding, not integrated |
| `../archive/perf-repack/`, `../archive/perf-repack-q6n8/` | Repacked decode/prefill layouts |
| `../archive/perf-slimq6/` | s198 **negative**: slim Q6 layouts 0.41–0.78×; traffic saving doesn't pay unpack |
| `../archive/perf-logits/` | token_embd Q6→Q4 requant eval |
| `../archive/perf-cacheblock/` | s139 **null**: row tiles flat ±1% [VM t1] |
| `../archive/perf-prefetch/` | s130 **null**: no prefetch distance wins; HW prefetcher tracks stream [VM t1] |

### Fusion (mostly closed)

| Dir | Finding |
|---|---|
| `../archive/perf-fusedqkv/` | s143: QKV already single-pass; fusion ceiling ~0.03% decode |
| `../archive/perf-topk/` | s154: threshold-select micro 215–389×; the afternoon's big win (→ v18-topk) |
| `../archive/engine-v18-fusedgateup/`, `../archive/engine-v18-fusedswiglu/` | See v18 table: no gain / do-not-ship |

### KV cache and attention

| Dir | Finding |
|---|---|
| `../archive/perf-kvq8/` | s150 per-row Q8 KV prototype — **superseded**: fails real-KV gate (s203) |
| `../archive/perf-real-kv/` | s203: per-row Q8 fails (outlier K channels); per-channel kchan128 passes quality, same bytes |
| `../archive/perf-kchan/` | s216: kchan128 **bytes only** — 59,136 B/tok but ~0.87× ctx1k / ~0.92× ctx4k vs f16 [VM t1 contended]; f16 stays default |
| `../archive/perf-kvf16-gate/` | s188 KV-f16 quality gate: ppl 21.9530 vs 23.2243, FLAG not improvement |
| `../perf-attention/`, `../archive/perf-attention-next/` | Online-softmax single pass, GQA KV-share/pair-share |
| `../archive/bench-longctx/` | s163: f32 KV 224 KiB/token, ctx32k infeasible on VM; attention half of decode by ~ctx2.8k |
| `../archive/perf-longctx-kvf16/` | s231: KV-f16 RSS halved exact ctx2k/4k; ctx4096 speed still owed — 4 memory-blocked honest no-runs (s273/s290/s328/s336, MemAvailable <1.59 GiB need); schedule idle VM/Colab |

### Memory, load, threads

| Dir | Finding |
|---|---|
| `../archive/perf-hugepages/` | s156: MADV_HUGEPAGE stream paired 0.822/0.869 [VM t1]; upstream surface blocker |
| `../archive/perf-madvise/` | s157 **null**: SEQUENTIAL/WILLNEED ~1.00 paired; only HUGEPAGE is a candidate |
| `../archive/perf-arena/` | s201: bump arena 99.9% THP-coverable vs 42.6% per-alloc; speed not claimed |
| `../archive/perf-loadtime/` | s158: parallel pread warm-only win; cold flat (VM IO throttle) → v18-parload |
| `../archive/perf-threads/` | Threading probe + fair ggml baseline |
| `../archive/perf-thread-overhead/` | s138: spin dispatch 0.144 µs [VM t2]; granularity is not the lever, bandwidth/quota is |

### Speculation, phone, asm (blocked/design)

| Dir | Finding |
|---|---|
| `../archive/perf-speculative/` | s169 **NO-GO**: prompt-lookup 1.20 tok/round vs verify ~15 decode steps [VM t1] |
| `../archive/perf-verify/` | s200 gate FAIL: batched verify c(k=4)≈4.2 steps vs ≤2.2 needed; speculation stays NO-GO |
| `../archive/perf-verify-vnni/` | s232+s302: vnni512nib verify c_step_est 2.174/2.177 vs ≤2.2 PASS reproducible [VM t1]; vs foreign VNNI decode (s329) re-gate c≈2.94, break-even α≈0.73 (s339), prompt-lookup NO-GO |
| `../perf-vnni-decode/` | s317: foreign-C VNNI decode prototype exact, paired c_matvec median 0.670/0.637 [VM t1], layout 1.417×; s305 gate (1) met at prototype level, integration gated on Jon foreign-C trust / upstream surface |
| `../archive/perf-mtp/` | s170 MTP design only; gated on download authorisation |
| `../archive/perf-neon/`, `../archive/perf-neon-repack/` | s134/s135 NEON SDOT design + ARM repack exact vs oracle; no phone numbers, compiler x86-only |
| `../archive/perf-q4asm-spike/`, `../archive/perf-q6asm-spike/` | s121/s122: proved maddubs asm cannot run in unproved engine today (`vpmaddubsw`=0); upstream ask |

## Benches, QA, fuzz

| Dir | What |
|---|---|
| `../archive/bench-fair/`, `../archive/bench-fair2/`, `../archive/bench-fair3/`, `../archive/bench-fair4/`, `../archive/bench-fair5/` | Interleaved engine vs ggml; fair5 is the v17 baseline (52.8% pp / 75.1% dec [VM t1]) |
| `../archive/bench-quiet/` | Sustained-loadavg-gated paired harness; attempts 5/6/8 COMPLETE [VM t1]: combine dec 1.033/0.991 (s272), optstrict 1.033/0.954 (s296), kvauto 1.040/0.960 (s332); attempt7 honest no-run (s320) |
| `../bench-runpod/` | Manual-only Runpod CPU pod bench workflow (rattle v17 vs ggml, A/A noise check, pod always deleted); every run spends Jon's money, dispatch only on his ask. s455 probe (`README.md`): cpu3c OUT (4 vCPU = 2 SMT cores; 8 vCPU A/A IQR 4–27%); rattle/ggml t1 0.46 pp / 0.65 dec [runpod-cpu3c t1], hypotheses checked |
| `../archive/bench-sampler/` | s193 temp/top-k sweep: paired 1.72–2.76×, controls ~1.0 [VM t1 contended] |
| `../bench-perplexity/` | s83+s204: 8-text corpus, 2605 tokens; kvf16 no measurable degradation, not an improvement |
| `../archive/bench-llama-ref/` | llama.cpp reference outputs (out-vm) for s164–s166 diffs; restore pack in LLAMA-RESTORE.md |
| `../bench-qa/` | s205+s223: 30-prompt QA + multi-engine harness; v17/v19-topk 28/30 (100% gen-id agreement), kvf16 27/30 parity [VM t1] |
| `../qa-bench/`, `../archive/qa-final/`, `../archive/qa-final-exact/`, `../archive/qa-thinkfix/` | Earlier QA harnesses/runs (v12, think-mask fix) |
| `../archive/bench-llama-match/`, `../archive/bench-logits-diff/` | s165/s166 our-side artifacts done; ggml diff **blocked** on llama.cpp binary (see LLAMA-RESTORE) |
| `../fuzz-tokenizer/` | s207: 7,199 texts exact roundtrip, 0 failures; not HF/llama golden-verified |
| `../fuzz-gguf/` | s206+s237: 125+50 mutated GGUFs, 0 crashes; consistent shapes load (metadata-driven); duplicate/overlap (s240), opt_* (s276), shape policy (s299) gaps closed in candidates, 21 probe flips; none shipped |
| `../archive/profile/`, `../archive/profile2/` | Per-phase timers (engine-repack, v11) |

## Proofs and foundations

Proofs are never weakened; labels are honest about proved vs tested.

| Dir | Status |
|---|---|
| `../crates/` | 5 proved crates: q4k-asm, q4k-block, q6k-block, matvec-proved, matvec-q6-proved; `q8k-quantize/` is s239 skeleton only (not compiled/proved/CI-wired). Engine itself is unproved |
| `../proof-repack/` | s173 equivalence *tested* exhaustive (1.38M+46k cases), not machine-proved |
| `../proof-q8quant/` | s174 bounds proved on paper under hypothesis H; producer obligations remain |
| `../proof-rmsnorm/` | s705 paper proof (s42+s175 re-derived, obligation 3 discharged by shipped ss guards 5/5) + harness 888 cases PASS in CI; not machine-checked |
| `../proof-softmax/` | s176 bounds conditional on exp assumptions; silent-NaN extremes documented |
| `../proof-f32/` | s238 f32 spec lemmas (to_bits/nearest_int/rounding/exp monotonicity): proved on paper + grid-tested, **not machine-checked**; upstream ask shapes |
| `../kernels/`, `../loader/`, `../tokenizer/`, `../sampler/` | Kernel layouts, GGUF loader, byte-BPE tokenizer, sampler oracle |
| `../archive/transformer/`, `../archive/transformer-s0/`, `../archive/transformer-s1/` | Transformer design + synthetic forward/KV/decode steps |
| `../tools/` | CI checks: transforms/fuzz/producers/QA/dispatch/tokenizer-compare/links/notebook (s334)/proved-CI (s343)/promotion-prep (s335)/threadpool-audit drift gate (s136/s140, proposed python-job step); `queue_hygiene_prep.py` dry-run only (s341, 11 retirements, Jon-gated); `kanban_status.py` board recount (last-line-wins counts, rule-7 line, `--self-test`) |

## Open gates (one line each)

- Promotion: executed — shipped engine-v20-residue (s687),
  rollback decode2; decision docs in `archive/` (S6).
- Foreign VNNI decode trust (DISPATCH-FOREIGN-TRUST /
  VNNI-INTEGRATION): gate-2 quiet c_matvec 0.694/0.690 [VM t1]
  (s329); do not bundle with promotion.
- Long-ctx KV-f16 ctx4096 speed: memory-blocked 4×; idle
  VM/Colab AB/BA owed, RSS saving exact.
- Colab notebook: validated in CI (s334/s347), never run
  end-to-end in Colab; [Colab tN] numbers owed.
- llama.cpp restore (LLAMA-RESTORE) — unblocks s164/s165/s166;
  download authorisation Jon's.
- Upstream filing (upstream/FILING-PACKET): order 01→06→03,
  `advise_pages` demoted after s304 null; filing Jon's call.
- Speculation: prompt-lookup NO-GO; draft break-even α≈0.73
  against VNNI decode denominator (s339) — denominator first.
- Queue hygiene execution + Gofile deletion: dry-run prep
  ready (s341), Jon approves choices first.
- Phone NEON pack final (s342): oracle suites PASS [VM],
  realme run owed; no phone numbers claimed.
- Execution-risk worktrees s155/s175/s196/s209: untouched
  pending Jon go-ahead. commandcode's lane: s136/s140 design
  docs landed (`THREADPOOL-DESIGN.md`, `FALSE-SHARING-AUDIT.md`,
  `tools/check_threadpool_audit.py`); s32 still todo.
