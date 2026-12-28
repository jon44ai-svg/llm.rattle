# CPU-llms idea log with Apache-2.0 attribution (s453)

Gate (kanban s453, Rank 50): idea map only —
`docs/CPU-LLMS-IDEAS.md` with file citations, no executed
reference code. Rank ideas by applicability to llm.rattle's
measured prefill/decode gaps vs ggml (north star: run Qwen
models faster than ggml on comparable hardware), mark
already-dead-end forms, and keep Apache-2.0 attribution so
any later port carries its NOTICE obligations. No model
downloads, no code ported or executed in this row.

## Hypotheses

Written before compiling the ranked log below (Jon
2026-12-28 00:45 IST, CLAUDE.md rule 12); sources had been
located (Lemonbuds/CPU-llms) but no ranking, dead-end
marking, or applicability verdict existed yet. This section
is not edited after results.

- H1 (coverage): at least 14 distinct CPU-llms methods will
  map to a named llm.rattle surface (prefill, decode,
  attention/KV, session, quality/bench, or Qwen4/MoE), each
  with a CPU-llms file citation and a local evidence dir or
  kanban row — a method with neither will be dropped, not
  padded in.
- H2 (ranking follows the gaps): the top tier will be
  dominated by prefill data-movement / unpack-free matmat
  and decode bytes-per-token levers, because the measured
  gaps are prefill-first (paired A/C pp 0.5382 / decode
  0.7734 [VM t1], `bench-fair6/` via STATUS.md; pp512
  paired 0.5227 / tg 0.6695 [VM t1], s411) and matmat is
  modelled 79.9% of prefill / 85.9% of decode (s410).
  Session/KV/quality ideas will rank below kernel ideas
  for the north star even where their upstream effect
  sizes are larger, because they do not move pp/tg vs
  ggml on a single cold prompt.
- H3 (already dead locally): at least 4 CPU-llms ideas
  will turn out already closed or null in the exact form
  tested here (candidates: glance 1-bit head prune,
  prompt-lookup/copy speculation without a real draft,
  software prefetch / page advice, per-row Q8 KV), and
  will be marked dead-end with the `docs/DEAD-ENDS.md`
  entry number rather than re-ranked as opportunities.
- H4 (form matters): at least 3 ideas that look dead at
  summary level will survive as a different form (e.g.
  per-dimension Q8 KV + f16 tail vs per-row Q8; copy
  continuation gated on verify cost; unpack-once pair vs
  slim repack), so the log must state the surviving form
  and its gate, not just the family name.
- H5 (attribution): the upstream licence/NOTICE position
  can be stated exactly from primary sources (repo
  README + NOTICE): code Apache-2.0, no weights in repo,
  models keep makers' licences, `patches/` carry an MIT
  llama.cpp/ggml notice, Apple matrix-unit knowledge from
  corsix/amx (MIT). No idea in this log requires copying
  code, so no NOTICE file is owed by this row; the log
  will state what a future port must add.
- H6 (no transfer of numbers): no CPU-llms tok/s figure
  will be usable as an llm.rattle expectation — different
  models (27–35B ternary/3-bit vs Qwen3-0.6B Q4_K_M),
  different hardware (4-vCPU Xeon AMX / M1 Max vs this
  VM), different denominators. Every upstream number
  quoted will carry its upstream machine/model label and
  be used only for mechanism plausibility, never as a
  predicted local ratio.

## Attribution (Apache-2.0)

Source project: **CPU-llms by Lemonbuds** —
<https://github.com/Lemonbuds/CPU-llms> (read 2026-12-28;
`main` as crawled that day). This log is an idea map
written from its documentation; **no CPU-llms code was
copied, ported, or executed for this row**, and no model
was downloaded.

Licence position, from primary sources:

- Code: Apache License 2.0 — repo `README.md` ("The code
  is under the Apache License 2.0") and `NOTICE`
  ("CPU-LLMs / Licensed under the Apache License,
  Version 2.0").
- No model weights in the repo; programs fetch models
  from their makers and each model keeps its maker's
  licence (`NOTICE` lists them: Meta Muse Glimmer 1.5
  30B Apache-2.0 + usage policy, PrismML Ternary Bonsai
  2.5 Apache-2.0 ex Qwen 3.8, TernaryNet T-Qwen4-35B-A3B
  and T-Inkling2-Mini Apache-2.0, Microsoft BitNet MIT,
  Qwen2.5-Coder Qwen Research License for patches only,
  etc.). An idea taken from a model card therefore does
  not license that model's weights.
- `patches/` change/extend llama.cpp+ggml (release
  b13550) under MIT, reproduced in `NOTICE`; knowledge of
  Apple's matrix unit is credited there to Peter
  Cawley's corsix/amx (MIT).

What a future port must do (Apache-2.0 §4, applied to
this repo, which currently has no `LICENSE`/`NOTICE`):
include the Apache-2.0 licence text, retain copyright/
attribution notices from any copied file, mark changed
files, and reproduce CPU-llms' `NOTICE` attributions (and
the MIT notice if anything derives from `patches/`) in a
`NOTICE` file shipped with the work. Reimplementing an
idea from this log in Rattle, with a citation to the
CPU-llms file that described it, is the preferred route
and still gets the citation line in the experiment dir.

Primary sources cited below (paths are in
Lemonbuds/CPU-llms): `README.md`, `NOTICE`,
`docs/methods.md` (numbered method table, cited as
"methods #n"), `docs/dead-ends.md`,
`engines/ternary/README.md` (Bonsai/Qwen3.8, Qwen4,
Inkling; points cited as "ternary #n"),
`engines/ternary/qwen4/README.md` ("qwen4 #n"), and the
Hugging Face model cards linked from those files for
licence/speed context only.

## The local gaps this ranking is against

- Shipped `engine-v19-kvauto` vs ggml, paired medians
  [VM t1]: pp128 0.5382 / decode 0.7734 (`bench-fair6/`);
  pp512 0.5227 / tg 0.6695 (`archive/bench-pp512/`, s411).
  Prefill is the larger gap; both are matmat-dominated
  (modelled 79.9% pp / 85.9% decode, s410).
- Therefore: prefill matmat/data-movement ideas rank
  first, decode bytes/token second, and ideas that only
  help repeated prompts, long context, many users, or a
  different model/quant rank below kernel ideas for the
  north star — however large their upstream effect.
- Upstream numbers are never local predictions (H6):
  CPU-llms measures 27–35B ternary/3-bit models on
  4-vCPU Xeon-AMX or M1 Max; llm.rattle measures
  Qwen3-0.6B Q4_K_M on this VM. Mechanisms transfer;
  ratios do not.

Status marks: **OPEN** (untested here in this form),
**DONE** (already landed/prototyped locally),
**GATED** (needs Jon decision/download/hardware),
**DEAD** (closed locally in this form — `docs/DEAD-ENDS.md`
entry cited; do not retry unchanged).

## Ranked ideas

| # | Idea (CPU-llms citation) | Hits | Status here | Verdict / gate |
|---|---|---|---|---|
| 1 | Prefill data-movement diet: results written position-major past caches, weights held in L1, inputs/sums loaded cache-bypassing, skip writer-only work far from prompt end, gate+up co-located so only products reach memory — ternary #4 (reading 17–29% less time, +5%, +3%, upstream Xeon-AMX) | Prefill | OPEN in NT-store/epilogue-layout form; neighbouring forms DEAD #16 resid/transpose blocking, #17 fused quant_repack standalone, #2 fused gate+up, #13 row-major epilogue | Highest-value untested prefill form. Gate: profile first (resid/epilogue share), then paired pp128/pp512 [VM t1] bit-identical; do not re-run rb64/rb128 blocking hoping for a different number |
| 2 | Unpack-free / tuple-lookup kernels: two weights per byte enter product as-is, 3 ternary weights as one table index, pair/triple forms sized to the ISA's lookup width — methods #4; ternary #2/#5, qwen4 #13 (`triple.h`, `duo.h`, `panels.h`, `narrow.h`) | Prefill + decode | Partially DONE/inconclusive: Q6 unpack-once pair s408 exact, paired 1.140/0.885 vs gate 1.15 [VM t1]; Q4 n8 s404 ~0.995 vs 1.08 gate, quiet rerun owed (`archive/perf-prefill5/`). Portable decode form DEAD #18; slim repack DEAD #7 | Surviving form is quiet-rerun + VNNI/maddubs-class dot (GATED s416 trust/upstream), not another portable tile. Gate: quiet paired matmat ≥1.15 [VM t1] bit-identical before integration |
| 3 | Multi-accumulator ILP: independent sums in rotation so no product waits on the previous add (latency 3 ticks), operand loaded one step ahead — ternary "Other processors"/`narrow.h`, `checks/cores.cpp`; qwen4 #8/#10 fixed tile order, no dependent products | Prefill + decode | OPEN as an explicit audit of current kernels | Cheap to check in disassembly/micro; plausible small win both regimes. Gate: micro paired ≥1.03 [VM t1] exact, else close |
| 4 | Several tokens per pass with a real draft/MTP head, calibrated acceptance odds, pass-cost-aware guess count — methods #1 (4.4–4.8 tok/pass Glimmer, upstream), ternary #6, qwen4 #5 | Decode | GATED; local substitutes DEAD #10 (prompt-lookup 1.20 tok/round, verify c(4)≈4.2 vs gate ≤2.2 [VM t1]), copy acceptance NO-GO s426, gated chain s427 | Only a real draft with measured α above break-even for the then-current verify denominator reopens this. Qwen3-0.6B ships no MTP head here; do not re-propose prompt-lookup |
| 5 | Long-copy echo drafting (copy source continuation, repeat seen edits, up to 95 tok/pass) — methods #1b, ternary #7 (`echo.h`) | Decode (edit workloads) | DEAD/GATED as #4: longest-match NO-GO vs c(N) s426 (`archive/perf-copy-acceptance/`), s427 gated on break-even | Workload-specific even upstream (1.3× edit replies); north-star decode on fresh text unaffected. Reopen only via s427's gate |
| 6 | Keeping an unchanged prompt beginning (exact prefix KV reuse) — methods #15 (4.07× over 12 questions on one file, upstream) | Prefill (repeated) | DONE candidate: s418 modelled 14.8–16.2× wall, s424 session API turn-2 prefill 4.97× paired [VM t1] contended (`archive/perf-session-s424/`); not promoted | Real wall-clock win, zero cold-prompt pp gain. Next step is promotion/session-API decision (Jon), not more kernel work |
| 7 | Per-dimension q8 KV for old tokens + f16 recent tail — methods #6 (`far.h`, `far_plain.h`; 128K ctx in 1 GB upstream), ternary #9 | Attention/KV, long ctx | DONE prototype s422 (`archive/perf-kvq8tail/`, quality proxy, flag-only); per-row form DEAD #8, kchan128 speed form DEAD #9 | Surviving form exactly as prototyped. Gate: engine `--kv q8tail` flag only if long-ctx target needs bytes; ppl/KL vs f16 + paired ctx4k speed [VM t1] |
| 8 | Sampled long-context attention: 4-bit key halves estimate weights, ~547/131k positions sampled with inverse-odds correction, heavy hitters exact — methods #7, ternary #9 (`older.h`, `search.h`) | Attention, ctx≫4k | OPEN, approximate; exact slab reuse DEAD #14, attention prefetch DEAD #5 | Irrelevant at pp128/ctx1k north-star benches; candidate only for a stated long-ctx target with KL/loss gate vs exact (upstream loss +0.002±0.0014 prose). Scrambled fixed randoms + adversarial-text caveat must carry over |
| 9 | Stages without barriers: ~1000 stages, idle thread recomputes a late lot, first finisher wins — methods #8 (+50% beside one busy program, upstream), ternary #10 (`stages.h`) | Threading t2+ | OPEN; dispatch-count form DEAD #11 (dispatch ~0.09% of step [VM t2]); threadpool candidate s447 exact, decode inconclusive | Helps under contention/quota, not fair t1 vs ggml. Gate: unquota'd t4/t8 fair bench s446; duplicate-work cost priced, exactness preserved |
| 10 | Expert shelf: MoE experts on disk, evict by P(needed)/layers-until-reuse (not LRU), early probabilistic reads, lossless smaller packed form for slow disks — methods #13, qwen4 #11 (`shelf.h`, `packed.h`) | Qwen4/MoE memory | GATED: design row s443; no Qwen4 download tonight (hard gate), no integration until a real file loads | Correct design to copy when Qwen4 lands; zero effect on Qwen3-0.6B dense gaps. Byte budget + replay simulation first, per s443 gate |
| 11 | Context save/load + cache repair after edits: persist long KV, repair only what an edit invalidated using per-token attention notes — methods #9/#9b, `engines/cache-repair`, ternary save/load | Session, long ctx | OPEN (save/load unbuilt here; prefix reuse #6 is the in-memory subset) | Large upstream wall-clock effect (seconds vs minutes at 126k ctx), approximate with stated limits. Rank below kernels: no pp/tg vs ggml movement. Needs exactness contract split: save/load exact, repair approximate+refresh |
| 12 | Glance head prune: 1-bit-per-weight bound, exact survivors only (~110 rows upstream), guesser shortlist evaluated first to raise the bound early — methods #14, ternary #12 (`glance.h`, `words.h`), qwen4 #3 | Decode logits | DEAD #15 locally: survivors 1.0/151936, argmax 32/32 synthetic, but glance/dense 1.05–1.11 paired [VM t1] (`archive/perf-lean52/`, s415) | Do not retry sign-sketch form. Reopen only if bit-packed popcount sketch measures cheaper than the dense Q6 head kernel itself, then real-corpus gate. Note upstream win depends on a 248k vocab / 355 MB head; Qwen3-0.6B head share is far smaller |
| 13 | Probabilistic output-matrix search (half-bit/weight, certified-ish) — methods #10 (`engines/bitnet/src/cert.h`) | Decode logits | DEAD-adjacent: same family as #12; upstream itself reports no gain at 16 positions/pass (`docs/dead-ends.md`) | Single-position only, proof target unproved upstream. Not a north-star lever here |
| 14 | Paced compute-while-fetching streams: lines requested at even pace, 16–32 KB ahead, from several pages in turn, ~90% of memory speed — methods #3, ternary #3 | Decode + prefill | DEAD #5 locally in tested forms: no prefetch distance wins [VM t1], HW prefetcher tracks repacked stream (`archive/perf-prefetch/`) | Reopen only with a non-sequential layout or different prefetcher hardware + paired >1.02×. Page-advice variant DEAD #6 likewise |
| 15 | Compact weights as the lever: ternary/3-bit trellis rounding fitted to original, fewer bytes/token — methods #2/#5, `engines/glimmer/rounding` | Decode + prefill (bytes) | GATED/out-of-scope for fair comparison: changes model/quant, needs downloads + quality gate; Q5_K/Q8_0 kernels restored s437–s441 instead | Legitimate product direction, illegitimate ggml-ratio claim (different weights). If pursued: KL vs original (s430 harness), whole-model gate, labelled as new quant — never vs Q4_K_M ggml as "faster engine" |
| 16 | Same bits on every processor: ISA replacements, own sin/pow, order-pinned sums — methods #12 (`tiles.h`, `avx2.h`, `neon.h`, `same.h`) | Correctness/proof | Partially DONE (gen_sha pins, proved crates); dispatch wiring GATED s417 | Aligns with proved-crate story; one checksum test for all machines is the transferable practice. No speed claim |
| 17 | Many requests in one pass, shared-prefix pages — methods #11 (`engines/glimmer-many`, 52 tok/s aggregate/32 req upstream) | Serving throughput | OPEN, out of north-star scope (single-user pp/tg) | Only if serving becomes a goal; aggregate tok/s must never be quoted against single-user ggml |
| 18 | Bench/quality audit discipline: speed counts only on whole-model minutes-long generate; quality vs original distribution (KL/top-k); interleaved A/B in same minutes on shared hardware; synthetic made-up-model checksums without the download — `docs/dead-ends.md` Withdrawn, ternary Checked (`checks/machine*.cpp`, `checks/same.py`) | Bench/correctness | DONE locally: s430 KL harness (mean KL 0.0498 vs ggml [VM t1], `archive/quality-kl/`), s432 minutes gate (`archive/bench-longgen/`), s431 dead-end registry (`docs/DEAD-ENDS.md`) | Adopted. Remaining transfer: synthetic-shape checksum harness for Qwen4 shapes before any download (supports s443/s449), and same-minutes interleaving already in bench-fair6 |

Also noted, not ranked (no north-star path): presence
penalty / LoopCD sampler shaping (ternary #11/#13 —
quality, model-specific), denormal flush in recurrent
state (qwen4 #10 — DeltaNet-specific; local proof crates
assume gradual underflow, `proof-f32/LEMMAS.md`, so FTZ
would need a proof-contract decision), activation
residual second row for outlier dims (qwen4 Flash Next
`TWICE` — numerics-changing, revisit only with KL gate),
Apple matrix-unit/AMX tile paths (hardware absent here;
foreign-C trust gate s416 governs any analogue), and
upstream dead ends that match local ones (entropy-coded
weights, layer/hidden-unit skipping, draft-tree growth,
sleeping at barriers — `docs/dead-ends.md`; consistent
with local DEAD #5/#10/#11, no action).

## Hypotheses checked

| # | Predicted | Measured (this log) | Verdict | What it changes |
|---|---|---|---|---|
| H1 | ≥14 methods map with upstream file + local dir/row | 18 ranked rows, each with CPU-llms file citation and local evidence dir, kanban row, or DEAD-ENDS entry | Held | Log is a map agents can act on without re-reading upstream |
| H2 | Top tier = prefill movement + decode bytes; session/KV/quality below kernels | Ranks 1–5 are prefill movement, tuple kernels, ILP, draft/copy decode; prefix/KV/repair at 6–11 despite larger upstream wall-clock effects | Held | Next kernel rows should come from ranks 1–3; ranks 6/11 are promotion/product decisions for Jon |
| H3 | ≥4 ideas already dead locally in tested form | 5 marked DEAD with entry numbers: glance #15, prompt-lookup/copy #10, prefetch #5, page advice #6, per-row Q8 #8 (plus slab #14, slim repack #7, portable decode #18, dispatch #11 in neighbouring forms) | Held | These families must not be re-proposed from CPU-llms enthusiasm; reopen conditions live in `docs/DEAD-ENDS.md` |
| H4 | ≥3 apparent dead ends survive as a different form | Per-dim q8+f16 tail (vs per-row), tuple/pair kernel quiet+VNNI form (vs slim/portable), copy gated on verify break-even, sampled attention (vs exact slab) — 4 stated with gates | Held | Form + gate, not family name, is the unit of future rows |
| H5 | Licence/NOTICE position statable exactly; no NOTICE owed by this row | Apache-2.0 code, no weights, per-model licences, MIT `patches/` + corsix/amx, all from `README.md`/`NOTICE`; this repo has no `LICENSE`/`NOTICE` and this row copied no code | Held | Future port checklist is in Attribution above; citation-per-experiment is the default route |
| H6 | No upstream tok/s usable as local expectation | Every upstream number above carries model/machine context and is used for mechanism only; local gaps quoted separately [VM t1] | Held | Any row citing this log must pre-register its own paired [VM t1] gate (rule 12) |
