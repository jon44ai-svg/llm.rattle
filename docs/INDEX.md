# llm.rattle index — docs, engines, perf, benches (s225, s248, s258, s262, optstrict s288, shapepolicy s312, kvauto s324)

Snapshot: main `14c3e32` (2026-12-27 evening, lean waves 1–5 +
quiet benches attempts 5–6 complete merged). Covers all 132 top-level
dirs; verified programmatically (zero missing mentions, zero broken
links) at this snapshot. This file is a map, not evidence:
each dir's own README/results are the record. Shipped engine is
**engine-v17** (Qwen3-0.6B Q4_K_M, unproved `-O3` build, greedy
pp128/gen128 `gen_sha 6f9867799d6f`). No `engine-v18-*`/`v19-*`
candidate is promoted; promotion is Jon's call (see ADOPTION).

Bench discipline everywhere below: every number is labelled
machine+threads (`[VM t1]`, `[VM t2]`, …); afternoon runs were
under severe parallel-worker contention on this 4-vCPU VM, so
**paired same-round ratios are the claims, absolutes are not
quotable** unless a dir says sequential/quiet. Never compare
numbers across machines. Quiet paired re-bench attempt 5 completed
(s272, `bench-quiet/`): combine dec paired 1.033 f32 / 0.991 f16
[VM t1], ranges straddle 1.0 — no regression, no settled speedup.

## Start here

| Doc | What it settles |
|---|---|
| [FINDINGS-2026-12-27.md](FINDINGS-2026-12-27.md) | Afternoon wins / nulls / blockers, wave by wave through wave 15 (s191+s215+s243) |
| [ADOPTION-2026-12-27.md](ADOPTION-2026-12-27.md) | **One decision for Jon**: promote combined parload2+score+strict form default `--kv f32`, gated on quiet run (s194+s221+s244, supersede s254) |
| [RELEASE-v19-candidate.md](RELEASE-v19-candidate.md) | v19 full candidate (full-kvflag) release notes + rollback (s213+s245); not shipped |
| [UPSTREAM-ASKS.md](UPSTREAM-ASKS.md) | Consolidated Open Rattle asks, ranked (s186) |
| [DISPATCH-FOREIGN-TRUST.md](DISPATCH-FOREIGN-TRUST.md) | Foreign-C dispatch/VNNI trust decision packet for Jon (s305); wait-upstream default |
| [DISPATCH-AUTOTUNE-ENGINE.md](DISPATCH-AUTOTUNE-ENGINE.md) | Engine wiring design for measured dispatch/autotune (s340); blocked on upstream surface or Jon trust call |
| [upstream/](upstream/README.md) | Five ready-to-file drafts (s212): `01-simd-float-int-cast.md`, `02-advise-pages.md`, `03-mixed-verdict-linking.md`, `04-unproved-asm-optin.md`, `05-aarch64-neon.md` |
| [PRODUCER-OBLIGATIONS.md](PRODUCER-OBLIGATIONS.md) | Proof-obligation discharge plan, assert-first (s197) |
| [GGUF-METADATA-AUDIT.md](GGUF-METADATA-AUDIT.md) | GGUF metadata validation: eps discharged, duplicates/overlap/optional-type/shape gaps + 106 probes (s236) |
| [QUEUE-AUDIT.md](QUEUE-AUDIT.md) / [QUEUE-BATCH2.md](QUEUE-BATCH2.md) / [QUEUE-BATCH3.md](QUEUE-BATCH3.md) / [QUEUE-BATCH4.md](QUEUE-BATCH4.md) / [QUEUE-BATCH5.md](QUEUE-BATCH5.md) / [QUEUE-BATCH6.md](QUEUE-BATCH6.md) | Kanban audits + refill tiers; old todo mostly gated/stale, batch-2 tasks tiered A/B/C (s195+s226) |
| [QUEUE-HYGIENE.md](QUEUE-HYGIENE.md) | Duplicate/stale/archive retirement plan, status-lag fixes (s249) |
| [LLAMA-RESTORE.md](LLAMA-RESTORE.md) | Pinned llama.cpp restore pack unblocking s164/s165/s166 (s210) |
| [OVERNIGHT-2026-12-26.md](OVERNIGHT-2026-12-26.md) | Overnight loop that produced the v2→v17 lineage |
| [CI-AUDIT-2026-12-27.md](CI-AUDIT-2026-12-27.md) / [GITHUB-ACTIONS.md](GITHUB-ACTIONS.md) | CI/proof audit and Actions setup |
| [`../CLAUDE.md`](../CLAUDE.md) | Repo rules: claim before working, bench labelling, notebook rule 11 |
| [`../notebooks/`](../notebooks/README.md) | Colab bench notebook, 34 candidate specs incl. kvauto default/`-auto`/`-f16` + shapepolicy + optstrict-kvguard + combine-strict `--kv` modes (s323); not yet run in Colab |
| [`../.kanban/`](../.kanban/items.jsonl) | Task board: append-only `items.jsonl` (last line per id wins) + `events.jsonl` |

Adoption summary (detail + gates in ADOPTION): the four earlier
decisions collapsed into one — promote the combined form
(topk stack + parload2 + guards + `--score` + GGUF-strict +
runtime `--kv f32|f16`, default f32 bit-identical;
`engine-v19-full-combine-strict` s255 is the final candidate,
identity gates exact) gated on one quiet paired run in both modes;
promote-now is defensible, minimal i16fix+topk is the alternative.
Caveats: `--kv auto` candidate exact opt-in T=4096 (s314,
default unchanged); any default threshold is Jon's call (s301);
`kv16_load` inf/NaN closed by s277, quiet-priced s296 (dec
1.033 f32 / 0.954 f16 [VM t1] — f16 short-ctx cost real).
Per-row Q8 KV is closed: do not integrate (s203); kchan128
is bytes-only (s216).

## Engine lineage (shipped path)

Sequential snapshots; only v17 ships. v16 is HOLD.

| Dir | Step |
|---|---|
| `../engine-synth/`, `../engine-real/` | GGUF→greedy end-to-end; Qwen3-0.6B answering in Rattle |
| `../engine-intdot/`, `../engine-repack/` | Integer-dot and repacked-layout engine experiments |
| `../engine-prefill/` | Chunked batched prefill in-engine |
| `../engine-threaded/`, `../engine-threaded2/` | Threading; v12 + persistent pool, row-groups/tiles |
| `../engine-v2/`, `../engine-v3/`, `../engine-v4/`, `../engine-v5/`, `../engine-v6/`, `../engine-v7/`, `../engine-v8/`, `../engine-v9/`, `../engine-v10/`, `../engine-v11/`, `../engine-v12/`, `../engine-v13/`, `../engine-v14/`, `../engine-v15/` | Kernel/prefill iterations (n4 tile, SIMD attention, Q4/Q6 decode+prefill kernels, repack slices); see each README |
| `../engine-v16/` | v15 + Q4 decode slice-meta16-u8 — HOLD, not shipped |
| [`../engine-v17/`](../engine-v17/README.md) | **Shipped.** v15 + decode GQA pair_fused + think-token mask fix |

## v18 candidates (one transform each, none promoted)

Each is an anchor transform from v17 with its own gates; "identical"
means greedy/seeded ids and `gen_sha 6f9867799d6f` unchanged.

| Dir | Task | Verdict |
|---|---|---|
| `../engine-v18-topk/` | s182 threshold-select top-k | **Win.** Seeded identical; temp decode paired ~1.7–2.1× [VM t1 contended] |
| `../engine-v18-i16fix/` | s181 i16 reduce wrap | **Correctness fix.** Wrap reachable in v17 (60960→−4576); exact fix, identical |
| `../engine-v18-fusedrope/` | s146 fused RoPE+QK-norm+KV | Candidate, identical, smaller; speed unproven (ceiling ~1.6% pp / 1.0% dec) |
| `../engine-v18-argmax/` | s153 fused greedy argmax | Identical; ceiling ~0.2% decode. Caveat: breaks `--score` unless disabled there (s192) |
| `../engine-v18-simdquant/` | s183 SIMD quantize_block | Identical; micro 1.11× vs Rattle scalar [VM t1]; blocked on upstream vector cast |
| `../engine-v18-kvf16/` | s149 f16 KV storage | Numerics changed (gen_sha differs); half KV bytes; quality gate FLAG-pass (s188/s204); flag, default off |
| `../engine-v18-parload/` | s202 parallel load | Identical at load-threads 1/2/4; warm load paired 0.40× t2 / 0.44× t4; t1 concat ~+10% (load path superseded by parload2) |
| `../engine-v18-parload2/` | s229 disjoint-slice parload | Identical; no t1 penalty (paired 0.888 median, read as neutral), t2 0.450× / t4 0.376× contended; re-stacked into v19 (s246/s251/s252) |
| `../engine-v18-kvflag/` | s228 runtime `--kv f32|f16` | Default bit-identical; f16 exactly s149 numerics; dual storage, only selected pair allocated; `--kv auto` designed, not implemented |
| `../engine-v18-guards/` | s208 P0 extreme guards | Identical normal inputs; 13/13 guard cases reject loudly; cost unmeasured |
| `../engine-v18-ppl/` | s83 `--score` NLL | Tooling; Gettysburg ppl 23.2243 [VM t1]; identical without flag |
| `../engine-v18-fusedgateup/` | s144 fused gate+up | Experiment; identical, no measurable gain, not default |
| `../engine-v18-fusedswiglu/` | s147 fused SwiGLU+quantize | **Do not ship.** Identical but destroys autovectorization (0.65–0.79×) |
| `../engine-v18-ggufstrict/` | s240 duplicate/overlap GGUF reject | Identical valid model; exactly six s236 gap probes flip to reject; fuzz counts unchanged |

## v19 stacks (combined candidates)

| Dir | Stack | Verdict |
|---|---|---|
| `../engine-v19/` | s184 i16fix+fusedrope+argmax+simdquant | Identical; redundant if full-kvflag promotes |
| [`../engine-v19-topk/`](../engine-v19-topk/README.md) | s189 five transforms + topk | Bit-identical stack; temp paired 1.667× contended; superseded as candidate by full-kvflag |
| `../engine-v19-kvf16/` | s192 v19-topk + kvf16 | Numerics changed, ppl 21.9530 exact; flag-gated as kvf16 |
| `../engine-v19-guards/` | s217 v19-topk + guards | Identical, 13/13 guard cases; quiet bench must price finite loop |
| `../engine-v19-parload/` | s218 v19-topk + parload | Identical load-threads 1/2/4; load paired 0.69× t2 / 0.60× t4 contended |
| `../engine-v19-full/` | s222 topk + parload + guards | Every bit-identical component in one dir; gen_sha identical load-threads 1/2/4, guards 13/13; quiet run must price guard loop + t1 concat |
| [`../engine-v19-full-kvflag/`](../engine-v19-full-kvflag/README.md) | s234 full + `--kv f32|f16` | **Promotion-shaped candidate.** Default bit-identical, f16 exactly kvf16 numerics, transforms 21/21; gated on quiet run both modes + Jon's call |
| `../engine-v19-ppl/` | s224 v19-topk + `--score` | Score lines byte-identical to v17 (ppl 23.2243); closes ppl leg of adoption gate |
| `../engine-v19-full-kvflag-parload2/` | s246 full-kvflag on parload2 | Exact both modes load-threads 1/2/4; t1 concat gone; supersedes s234 |
| `../engine-v19-full-kvflag-score/` | s247 full-kvflag + `--score` | Score 315/315 lines byte-identical both modes (ppl 23.2243 / 21.9530) |
| `../engine-v19-full-kvflag-parload2-strict/` | s251 s246 + GGUF-strict | Exact both modes; six gap probes flip; transforms 25/25; parallel final form |
| `../engine-v19-full-combine/` | s252 parload2+kvflag+`--score` | Exact both modes, score byte-identical, guards 13/13; superseded by s255 |
| [`../engine-v19-full-combine-strict/`](../engine-v19-full-combine-strict/README.md) | s255 s252 + GGUF-strict | Final candidate; quiet paired dec 1.033 f32 / 0.991 f16 [VM t1] (s272), promotion Jon's call |
| [`../engine-v19-optstrict-kvguard/`](../engine-v19-optstrict-kvguard/README.md) | s276+s277 s255 + opt_* strict + kv16 inf/NaN guard | Exact both modes, 17 probe flips, transforms 28/28; quiet dec 1.033 f32 / 0.954 f16 [VM t1] (s296) |
| [`../engine-v19-shapepolicy/`](../engine-v19-shapepolicy/README.md) | s299 optstrict-kvguard + Q4_K/Q6_K `ne0 % 256` shape policy | Exact both modes load-threads 1/2/4, 21 probe flips, score byte-identical; load-time check only, no speed claim; not promoted |
| [`../engine-v19-kvauto/`](../engine-v19-kvauto/README.md) | s314 shapepolicy + opt-in `--kv auto` T=4096 (s301 B) | Exact boundary cap4095/4096/4097 tiny probe, real auto == f32 pin; default unchanged, promotion Jon's call |

## Perf experiments

Grouped by question. Nulls and negatives are results: they close
levers. Design-only dirs contain no measurements of the target.

### Kernels, dispatch, roofline

| Dir | Finding |
|---|---|
| `../perf-roofline/` | s118: decode kernel-bound, not DRAM-bound (triad 38.10 GB/s [VM t1]) |
| `../perf-dispatch/` | s133: per-machine measured dispatch; AVX512-VNNI ~0.47× streaming here [VM t1] |
| `../perf-autotune/` | s199: autotune prototype, 10/10 picks decode VNNI-256 / prefill AVX512 [VM t1] |
| `../perf-dispatch-integrate/` | s230: dispatch library, 5/5 auto picks VNNI-256/AVX512 [VM t1]; engine wiring blocked on upstream CPUID/asm surface or foreign-C trust call |
| `../perf-q8quant/` | s120: SIMD Q8 quantizer identical to scalar, ~2.5× micro [VM t1] |
| `../perf-decode2/`, `../perf-decode-next/`, `../perf-decode-q6/` | Q4/Q6 decode kernel iterations feeding v7–v15 |
| `../perf-intdot/` | Integer Q8×Q4/Q6 matvec prototype |
| `../perf-prefill/`, `../perf-prefill2/`, `../perf-prefill3/`, `../perf-next/` | Batched prefill matmat prototypes (n8 tile, vector epilogue) |
| `../perf-repack/`, `../perf-repack-q6n8/` | Repacked decode/prefill layouts |
| `../perf-slimq6/` | s198 **negative**: slim Q6 layouts 0.41–0.78×; traffic saving doesn't pay unpack |
| `../perf-logits/` | token_embd Q6→Q4 requant eval |
| `../perf-cacheblock/` | s139 **null**: row tiles flat ±1% [VM t1] |
| `../perf-prefetch/` | s130 **null**: no prefetch distance wins; HW prefetcher tracks stream [VM t1] |

### Fusion (mostly closed)

| Dir | Finding |
|---|---|
| `../perf-fusedqkv/` | s143: QKV already single-pass; fusion ceiling ~0.03% decode |
| `../perf-topk/` | s154: threshold-select micro 215–389×; the afternoon's big win (→ v18-topk) |
| `../engine-v18-fusedgateup/`, `../engine-v18-fusedswiglu/` | See v18 table: no gain / do-not-ship |

### KV cache and attention

| Dir | Finding |
|---|---|
| `../perf-kvq8/` | s150 per-row Q8 KV prototype — **superseded**: fails real-KV gate (s203) |
| `../perf-real-kv/` | s203: per-row Q8 fails (outlier K channels); per-channel kchan128 passes quality, same bytes |
| `../perf-kchan/` | s216: kchan128 **bytes only** — 59,136 B/tok but ~0.87× ctx1k / ~0.92× ctx4k vs f16 [VM t1 contended]; f16 stays default |
| `../perf-kvf16-gate/` | s188 KV-f16 quality gate: ppl 21.9530 vs 23.2243, FLAG not improvement |
| `../perf-attention/`, `../perf-attention-next/` | Online-softmax single pass, GQA KV-share/pair-share |
| `../bench-longctx/` | s163: f32 KV 224 KiB/token, ctx32k infeasible on VM; attention half of decode by ~ctx2.8k |
| `../perf-longctx-kvf16/` | s231 partial: KV-f16 RSS halved exact ctx2k/4k [VM t1 contended]; speed magnitude owed quiet rerun |

### Memory, load, threads

| Dir | Finding |
|---|---|
| `../perf-hugepages/` | s156: MADV_HUGEPAGE stream paired 0.822/0.869 [VM t1]; upstream surface blocker |
| `../perf-madvise/` | s157 **null**: SEQUENTIAL/WILLNEED ~1.00 paired; only HUGEPAGE is a candidate |
| `../perf-arena/` | s201: bump arena 99.9% THP-coverable vs 42.6% per-alloc; speed not claimed |
| `../perf-loadtime/` | s158: parallel pread warm-only win; cold flat (VM IO throttle) → v18-parload |
| `../perf-threads/` | Threading probe + fair ggml baseline |
| `../perf-thread-overhead/` | s138: spin dispatch 0.144 µs [VM t2]; granularity is not the lever, bandwidth/quota is |

### Speculation, phone, asm (blocked/design)

| Dir | Finding |
|---|---|
| `../perf-speculative/` | s169 **NO-GO**: prompt-lookup 1.20 tok/round vs verify ~15 decode steps [VM t1] |
| `../perf-verify/` | s200 gate FAIL: batched verify c(k=4)≈4.2 steps vs ≤2.2 needed; speculation stays NO-GO |
| `../perf-verify-vnni/` | s232: nibble-packed AVX512-VNNI verify c_step≈2.169 vs ≤2.2 gate — borderline, per-run medians straddle; quiet re-bench decisive, prompt-lookup still NO-GO |
| `../perf-vnni-decode/` | s317: foreign-C VNNI decode prototype exact, paired c_matvec median 0.670/0.637 [VM t1], layout 1.417×; s305 gate (1) met at prototype level, integration gated on Jon foreign-C trust / upstream surface |
| `../perf-mtp/` | s170 MTP design only; gated on download authorisation |
| `../perf-neon/`, `../perf-neon-repack/` | s134/s135 NEON SDOT design + ARM repack exact vs oracle; no phone numbers, compiler x86-only |
| `../perf-q4asm-spike/`, `../perf-q6asm-spike/` | s121/s122: proved maddubs asm cannot run in unproved engine today (`vpmaddubsw`=0); upstream ask |

## Benches, QA, fuzz

| Dir | What |
|---|---|
| `../bench-fair/`, `../bench-fair2/`, `../bench-fair3/`, `../bench-fair4/`, `../bench-fair5/` | Interleaved engine vs ggml; fair5 is the v17 baseline (52.8% pp / 75.1% dec [VM t1]) |
| `../bench-quiet/` | s185+s214+s242+s250 sustained-loadavg-gated paired harness (per-run recheck/abort) incl. fullkv both modes; attempts s190+s227+s250+s259 honest no-runs, attempt5 COMPLETE s272 combine dec 1.033 f32 / 0.991 f16 [VM t1] |
| `../bench-sampler/` | s193 temp/top-k sweep: paired 1.72–2.76×, controls ~1.0 [VM t1 contended] |
| `../bench-perplexity/` | s83+s204: 8-text corpus, 2605 tokens; kvf16 no measurable degradation, not an improvement |
| `../bench-llama-ref/` | llama.cpp reference outputs (out-vm) for s164–s166 diffs; restore pack in LLAMA-RESTORE.md |
| `../bench-qa/` | s205+s223: 30-prompt QA + multi-engine harness; v17/v19-topk 28/30 (100% gen-id agreement), kvf16 27/30 parity [VM t1] |
| `../qa-bench/`, `../qa-final/`, `../qa-final-exact/`, `../qa-thinkfix/` | Earlier QA harnesses/runs (v12, think-mask fix) |
| `../bench-llama-match/`, `../bench-logits-diff/` | s165/s166 our-side artifacts done; ggml diff **blocked** on llama.cpp binary (see LLAMA-RESTORE) |
| `../fuzz-tokenizer/` | s207: 7,199 texts exact roundtrip, 0 failures; not HF/llama golden-verified |
| `../fuzz-gguf/` | s206+s237: 125+50 mutated GGUFs, 0 crashes; consistent shapes load (metadata-driven); duplicate/overlap gaps closed by s240 ggufstrict candidate; opt_*/shape gaps remain |
| `../profile/`, `../profile2/` | Per-phase timers (engine-repack, v11) |

## Proofs and foundations

Proofs are never weakened; labels are honest about proved vs tested.

| Dir | Status |
|---|---|
| `../crates/` | 5 proved crates: q4k-asm, q4k-block, q6k-block, matvec-proved, matvec-q6-proved; `q8k-quantize/` is s239 skeleton only (not compiled/proved/CI-wired). Engine itself is unproved |
| `../proof-repack/` | s173 equivalence *tested* exhaustive (1.38M+46k cases), not machine-proved |
| `../proof-q8quant/` | s174 bounds proved on paper under hypothesis H; producer obligations remain |
| `../proof-softmax/` | s176 bounds conditional on exp assumptions; silent-NaN extremes documented |
| `../proof-f32/` | s238 f32 spec lemmas (to_bits/nearest_int/rounding/exp monotonicity): proved on paper + grid-tested, **not machine-checked**; upstream ask shapes |
| `../kernels/`, `../loader/`, `../tokenizer/`, `../sampler/` | Kernel layouts, GGUF loader, byte-BPE tokenizer, sampler oracle |
| `../transformer/`, `../transformer-s0/`, `../transformer-s1/` | Transformer design + synthetic forward/KV/decode steps |
| `../tools/` | CI checks: `check_transforms.py` (s211, 25/25 transforms), `check_fuzz.py` (s220), `check_producers.py` (s233 memcmp gate, 14 cases), `check_qa.py` (s235) |

## Open gates (one line each)

- Quiet paired re-bench (`bench-quiet/`, sustained gate s242; retry with no sibling workers) — gates full-kvflag promotion both `--kv` modes, guards cost, parload t1, kvf16 neutrality.
- llama.cpp restore (LLAMA-RESTORE) — unblocks s164 ppl / s165 greedy / s166 logits ggml cross-checks.
- Upstream Open Rattle (upstream/ drafts): vector f32→i32 cast, `advise_pages`, mixed-verdict linking, aarch64.
- Speculation stays NO-GO: VNNI verify is borderline (s232 c≈2.169, not robust) and prompt-lookup acceptance fails regardless; needs quiet re-bench + draft model + Rattle reachability.
- GGUF loader strictness: duplicate/overlap closed in s240/s251 candidates; opt_* wrong-type, unimplemented keys, shape policy still open (s236 audit items 2–3).
- Final promotion stack merges s251 (strict) + s252 (score) into one dir, re-gated on identity suite, then quiet run both modes (ADOPTION s254).
- Phone/NEON and larger/Qwen3.5+ models gated on device/download authorisation; s32 Q6 asm is commandcode's lane.
