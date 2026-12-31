# Qwen4 tier C5–C10 plan + unknowns register

Created 2027-01-01 on Jon's "Also plan C5-10 and what known unknowns
and unknown unknowns there are and how to test or validate them".
Planning only: no code, no pod, no spend, no board edits in this doc.
Board rows for C5–C10 are **proposed specs** at the end; the C1–C4
implementation coordinator owns s738–s742 and row-number assignment.

Companion: `docs/qwen4-tier-c-waves.md` (wave 0–C4, s738–s742).
Jon's direction (2027-01-01): implement through C4, then ONE final
$1 benchmark pod (paired bench + MMLU-Pro letter-scoring). Paris is a
correctness gate, not a hard test.

## Where C4 leaves us (assumed, to be replaced by measured actuals)

Baseline [runpod-cpu3g-16 AMD EPYC 9655P AVX-512+VNNI, r1, A/A
unmeasured]: candidate scalar t1 pp ~1.47 / decode 0.236 tok/s vs
ggml t1 pp128 12.66 / tg128 2.43, t8 51.03 / 12.22 (~0.12× pp /
~0.10× decode, direction-only). C1 threading, C2 Rattle-native SIMD +
Q8 activation quant, C3 grouped matmat/repack/prefetch, C4 parity
attempt. Priced C4 outcome: decode ≥1.0× t8 plausible not promised,
prefill ≥1.0× unlikely. **Every C5–C10 estimate below is conditional
on the final $1 bench+MMLU-Pro verdict**; if C4 lands at 0.5× decode,
C5–C10 sequencing still holds but speed expectations reprice.

Estimate honesty: C5–C10 ranges are wider than C1–C4 (±2–3×). Tier
A/B landed far under price because assets existed; C5+ work is
progressively less asset-rich (proofs, long-context, serving), so no
A/B discount is applied. Pod $ assumes cpu3g-16-class ~$0.64/hr and
Jon-approved caps per gate; no standing spend authorization is implied
by this plan.

## Sequencing logic

C5 hardens correctness before anything builds on it. C6 proves the
architecture's headline feature (long context) actually scales. C7
moves from rented EPYC to Jon's real target (3450U, 16 GB). C8
generalizes (quants, qwen35 family) only after one model is solid on
one target. C9 serving multiplies throughput only if single-stream is
worth serving. C10 proved kernels + release is the north-star tier D,
last because proofs over a moving kernel are wasted work.

Dependencies: C5 → C6 → C7; C8 after C5 (numerics) and ideally C7
(memory ceiling informs quant choice); C9 after C7 (serving shape
depends on target); C10 after C2/C3 kernels freeze, can overlap C8/C9
in parallel lanes.

## C5 — Correctness hardening: close s736, tokenizer, numerics

Goal: candidate is *provably the same model* as ggml within a stated
tolerance, on hard prompts, not just Paris/MMLU-Pro-letter.

Work:
- s736 residual isolation: per-layer diff vs s115/ggml-all-F32 on the
  synthetic fixture (QSA off, PLE removed residual ~0.15 at pos1);
  bisect delta-net state update, attn-KV, HC combine order/precision.
- Native tokenizer encode at vocab 248320 (currently prompt IDs route
  via ggml; s545 candidate exists unverified at real vocab): BPE merge
  table from GGUF metadata, chat template rendering, special tokens.
- Numerical robustness suite: teacher-forced KL vs ggml across prompt
  classes (prose, code, Hebrew/multilingual, math, repeated tokens,
  long), activation-quant (C2) KL before/after per class.
- Determinism: same prompt+threads → bitwise same ids across runs and
  thread counts (or documented non-determinism source); checkpoint/
  resume mid-generation equivalence.

Expected gain: no speed; unblocks every later correctness claim.
Gate: s736 root cause named + fixed or bounded with mechanism;
tokenizer encode == ggml ids on ≥10k strings incl. edge cases; KL
mean per class within s733 tolerance (~0.2 top-logit), no class >2×
Paris baseline (0.0967); determinism bitwise or explained.
Kill/park: if s736 is ggml-side numerics (like s733 was), document and
close without patching candidate; if tokenizer metadata is
insufficient in GGUF, park native encode, keep ggml-ID route labelled.
Agent-min 480–960, Jon-min 10–20, pod ~$0.30–0.60 (one KL pod).
3450U/phone transfer: full (correctness is host-independent).

## C6 — Long context: QSA + delta-net scaling

Goal: prove ctx 8k/32k/128k correctness and measure scaling; QSA
top-k 2048 and delta-net state are the arch's reason to exist and are
currently exercised only at Paris length (~30 tok prompt).

Work:
- Needle/retrieval + perplexity-vs-position at 8k/32k/128k, candidate
  vs ggml same prompts; QSA selection overlap vs ggml indexer.
- Delta-net state drift: long-gen (2k+ tok) logit drift vs ggml
  teacher-forced; state checkpoint size/restore at depth.
- KV/indexer memory accounting vs ctx; prefill chunking correctness
  (chunked == single-shot bitwise on synthetic, KL on real).
- Bench pp at ctx depths (pp128@8k, pp512@32k) paired vs ggml.

Expected gain: no ratio gain promised; discovers whether long-ctx is
a candidate advantage (delta-net O(1) state) or a liability.
Gate: retrieval accuracy within noise of ggml at each depth; no
drift blow-up (KL/position flat, not growing); memory model matches
measured RSS within 10%.
Kill/park: if QSA selection diverges at depth (top-k binds
differently), file as semantics row and cap claimed ctx at last
passing depth; 128k pod cost may force 32k as the priced ceiling.
Agent-min 600–1,200, Jon-min 10–20, pod ~$0.60–1.50 (long prefill
is the cost driver; candidate pp is the bottleneck).
Transfer: mechanism yes; 3450U long-ctx is shelf+KV bound, likely
8k practical ceiling — measured in C7, not assumed.

## C7 — Real target: 3450U residency + Jon-run bench

Goal: first honest number on Jon's PC (Ryzen 5 3450U, AVX2, no
VNNI/AVX-512, 4C/8T, 16 GB) — RunPod EPYC ratios do not transfer.

Work:
- Shelf tuning for 16 GB: resident 2.17 GB + shelf ~8 GB (f≈0.44)
  + head/PLE gather; expert-miss traffic ~320 MB/tok estimated;
  prefetch overlap with dense compute; mmap vs pread on Windows/WSL2
  (Jon's stack: decide WSL2 vs native, measure both if cheap).
- AVX2-only dispatch audit: no AVX-512/VNNI path taken, host-gen
  dispatch table entry for Zen+ (3450U) verified, not assumed.
- Jon-run bench package: exact commands, version-pinned, heartbeat,
  log export; pp128/tg32 interleaved vs ggml on his machine.
- Memory ceiling: hard RSS cap mode (e.g. ≤12 GB) with named reject
  instead of OOM; load/startup latency budget.

Expected: decode ~1–3 tok/s estimated after C1+C2 (unmeasured,
shelf-bound); ratio vs ggml-on-3450U unknown — ggml is also far
slower there than on EPYC, ratio could be better or worse than pod.
Gate: Jon-run paired numbers with host label [3450U tN], A/A spread,
RSS under cap, Paris+MMLU-Pro subset ids match pod verdicts.
Kill/park: if shelf-miss traffic makes decode <0.5 tok/s, park 3450U
resident claim; pivot C8 quant choice (smaller quant) before retry.
Agent-min 480–960, Jon-min 30–60 (his machine time is the gate),
pod $0.
Phone transfer: shelf/prefetch design transfers; ARM kernels do not
(C10 feasibility).

## C8 — Generality: quant variants + qwen35 family

Goal: engine is not a one-file trick: other quants of Qwen4 and the
qwen35 arch (Qwen3.5/3.8, metadata-only today, queue disabled —
download still needs Jon's per-model manifest approval).

Work:
- Quant matrix: Q8_0 / IQ4_XS-class / UD-IQ1_S-class files (PLE table
  constant 11.52 GB dominates small quants); loader accepts, kernels
  dispatch, KL vs Q4_K_M baseline per quant.
- Requant/ternary probe only if KL-gated (pre-registered: mean KL
  ≤0.07 vs BF16-class reference, top-1 flips ≤3%; dense requant died
  at 1.7B KL 0.141 — MoE experts may differ, probe cheap, kill fast).
- qwen35 trunk delta vs qwen4exp (hybrid 18 linear + 6 full at 0.8B
  scale known); synthetic fixture first, real file only on Jon
  manifest approval.
- Multi-model registry: arch dispatch table, per-arch gates in CI.

Expected: smaller-quant decode gain via bytes (IQ1_S-class resident
~9.8 GB fits 3450U shelf far better); qwen35 = new model support.
Gate: each quant/arch Paris + KL + paired ratio labelled; requant
kill gate as above, no speed claim vs different-weights ggml.
Kill/park: quant with no ggml denominator kernel = correctness only,
labelled; qwen35 real download stays Jon-gated regardless of code.
Agent-min 720–1,440, Jon-min 20–40 (+ manifest decisions), pod
~$0.60–1.20.
Transfer: high — smaller quants are the 3450U/phone path.

## C9 — Serving: prefix cache, batching, speculative

Goal: throughput/latency beyond single-stream, only if C7 numbers make
serving worth it.

Work:
- Prefix/KV cache reuse across requests (delta-net state snapshot +
  QSA KV), cache-hit correctness bitwise.
- Continuous batching / multi-sequence decode: grouped expert
  matmat across sequences (MoE batching is where experts amortize).
- Speculative decoding: draft model options (Qwen3-0.6B dense?
  self-draft via early layers? MTP if weights expose it — unknown,
  check metadata first); acceptance-rate measurement before building.
- Serving harness: latency percentiles, tokens/s aggregate vs ggml
  server same host, backpressure/memory bounds.

Expected: aggregate throughput 2–5× single-stream at batch 4–8 if
expert amortization holds; speculative 1.3–2× decode if acceptance
≥60% (unmeasured, draft quality is the risk).
Gate: output ids identical to single-stream greedy (batching must not
change results); aggregate ratio vs ggml labelled; speculative
acceptance + net speedup both reported, gross draft cost included.
Kill/park: acceptance <40% or batching sync eats gains → park
speculative, keep prefix cache only.
Agent-min 960–1,920, Jon-min 20–40, pod ~$1.00–2.00.
Transfer: prefix cache yes; batching mainly pod/server; speculative
helps 3450U if draft is tiny and resident.

## C10 — Proved kernels (tier D) + release + ARM feasibility

Goal: north-star form: kernels with Rattle proofs, shipped-quality
release, and a priced phone decision.

Work:
- Proofs: Q4_K/Q8_0 int-dot matvec equivalence to scalar reference,
  delta-net state update invariant, shelf pinning safety (no
  use-after-evict), tokenizer round-trip. Scope proofs to kernels
  frozen since C2/C3; unproved fast path stays behind flag.
- Upstream tracking: Rattle/Open Rattle compiler pin upgrades
  (f7dca19eebf4 current), llama.cpp qwen4exp changes re-diffed per
  release; CI matrix across compiler pins.
- Release: versioned candidate, changelog, reproducible build,
  bench-result archive; promotion decision is Jon's, separate.
- ARM/phone feasibility spike (realme Dimensity 7050, 12 GB, no
  FEAT_I8MM, SDOT present): NEON int-dot kernel bench synthetic,
  shelf on UFS, thermal sustained vs burst; go/no-go priced, not a
  port commitment. Faithful 35B won't sustain 30 tok/s there
  (qwen4-phone verdict); C10 answers "what would it sustain".

Expected: no speed gain; trust/release gain. Proof coverage is the
deliverable, stated as % of hot-path MACs under proved kernels.
Gate: proved == scalar bitwise on gate suite; release builds
reproducible; ARM spike numbers labelled [realme tN] synthetic-only.
Kill/park: proof effort >2× estimate on first kernel → prove only
matvec, document rest as tested-not-proved; ARM <2 tok/s sustained
estimate → park phone, keep qwen4-phone surgery route separate.
Agent-min 1,440–3,600, Jon-min 30–90, pod ~$0.50–1.00.
Transfer: proofs yes; ARM spike is the phone decision input.

## C5–C10 totals

| wave | agent-min | Jon-min | pod $ | headline deliverable |
|---|---:|---:|---:|---|
| C5 correctness hardening | 480–960 | 10–20 | 0.30–0.60 | s736 closed, tokenizer, KL by class |
| C6 long context | 600–1,200 | 10–20 | 0.60–1.50 | ctx 8k–128k verdict |
| C7 3450U target | 480–960 | 30–60 | 0 | Jon-machine paired numbers |
| C8 quants + qwen35 | 720–1,440 | 20–40 | 0.60–1.20 | generality, smaller-quant path |
| C9 serving/speculative | 960–1,920 | 20–40 | 1.00–2.00 | aggregate throughput |
| C10 proved + release + ARM | 1,440–3,600 | 30–90 | 0.50–1.00 | tier D proofs, phone go/no-go |
| **Total** | **4,680–10,080** | **120–270** | **~3.00–6.30** | |

## Known unknowns register

Each: why it matters / current evidence / test design + gate / cost /
when / decision unblocked. Ordered by decision value.

### KU1. s736 residual source (~0.15 logit diff, pos1, QSA off, PLE removed)
Why: every KL gate (C2, C5, C8) inherits this unexplained floor.
Evidence: s733 verdict — ggml Q8_0 activation quant explains the big
diff; residual persists all-F32. Test: per-layer activation diff vs
s115 reference on synthetic fixture, bisect delta-net/attn-KV/HC;
gate = component named, diff reproduced by toggling it. Cost
240–480 agent-min, pod $0 (synthetic). When: C5 first. Unblocks:
KL tolerance honesty, C2 gate calibration.

### KU2. Rattle `std::simd` codegen quality on expert shapes (2048×512)
Why: C2's 3–6× assumes residue Q4_K dense-shape precedent transfers
to narrower expert rows. Evidence: kernels-qwen4 foreign-C AVX2 dot
1.57–1.98 GMAC/s; no Rattle-native expert-shape number. Test: kernel
microbench synthetic shapes [VM labelled, contended noted], scalar vs
SIMD ratio + asm inspection for spills; gate ≥3× scalar. Cost
120–240 agent-min, pod $0. When: C2 start (already in C2 scope;
listed because C3/C4 pricing depends on it). Unblocks: foreign-C
trust decision (only needed if Rattle-native falls short).

### KU3. Thread sync overhead at ~1,000 matvecs/token
Why: C1 t8 3–5× assumes row-parallel sync doesn't eat gains.
Evidence: residue thread::scope precedent at dense shapes; Qwen4 has
far more, smaller matvecs. Test: synthetic trunk t1/t2/t4/t8 scaling
curve + per-matvec overhead timer; gate t8 ≥2.5× t1. Cost 60–120
agent-min. When: C1. Unblocks: C3 prefetch design, C9 batching shape.

### KU4. RunPod host noise / A/A spread
Why: claimable ratios need A/A IQR ≤3%; session-2 loadavg was 55–93
host-visible, ggml Paris pp moved 39.86→25.95 across sessions.
Evidence: two Paris sessions, same CPU model, different absolutes.
Test: final $1 bench interleaved ABAB + ggml A/A arm; gate IQR ≤3%
or verdict inconclusive-direction-only. Cost: inside $1 cap. When:
final bench. Unblocks: whether pod ratios are claimable at all, or
benching must move to quieter host (Hetzner dedicated priced earlier).

### KU5. Load 101.6 s split (resident vs shelf-miss vs prefill)
Why: startup latency and C7 shelf design depend on which dominates.
Evidence: unsplit in Paris evidence; shelf misses 4.70 GB during
prefill, 0 evictions. Test: component timers in candidate (load /
first-step / per-token head-experts-dense), synthetic + final pod.
Cost 60–120 agent-min. When: C1 (timers) + final bench (real split).
Unblocks: C7 prefetch priority, C9 cold-start claims.

### KU6. MMLU-Pro letter-scoring vs generative gap
Why: letter argmax ≠ CoT generative accuracy; candidate≈ggml on
letters could hide generative divergence (or vice versa). Evidence:
none yet; method chosen for $1 cap feasibility. Test: small generative
subset (20 questions, greedy, exact-match letter extraction) on same
pod if time, else C5 pod; gate = agreement letter-vs-generative
reported, not assumed. Cost 120–240 agent-min + pod minutes. When:
final bench if fits, else C5. Unblocks: how strong the quality claim
is; whether bigger eval is worth buying.

### KU7. Tokenizer encode correctness at vocab 248320
Why: native prompts currently route IDs via ggml; serving/C7 need
own encode. Evidence: s545 candidate, unverified at real vocab/chat
template. Test: differential encode vs ggml on ≥10k strings (code,
Hebrew, emoji, whitespace edge cases, special tokens); gate 100%
id equality or named exceptions. Cost 120–300 agent-min. When: C5.
Unblocks: standalone candidate, C9 serving.

### KU8. QSA behavior when top-k binds at long ctx
Why: Paris ctx ~46 tok never binds top-k 2048; selection semantics
verified only synthetic/dense. Evidence: s733 code-read + synthetic;
no real long-ctx data. Test: C6 retrieval + indexer overlap vs ggml
at 8k/32k; gate overlap/accuracy within noise. Cost inside C6.
When: C6. Unblocks: claimed context length.

### KU9. Delta-net state drift over long generation
Why: recurrent state errors compound; Paris gen was 8 tokens.
Evidence: synthetic exact short; s736 residual may be state-related.
Test: teacher-forced KL vs position to 2k tok, candidate vs ggml;
gate KL flat vs position. Cost 120–240 agent-min + pod ~$0.20.
When: C5/C6. Unblocks: long-gen trust, C9 state snapshot design.

### KU10. PLE hash semantics/collisions
Why: 11.52 GB IQ4_NL n-gram table, blk.1 only; hash collisions are
by-design in model, but our gather must match ggml exactly.
Evidence: synthetic exact; real-file gather exercised in Paris PASS.
Test: differential PLE row ids/values vs ggml on adversarial n-grams
(repeated, rare, multilingual); gate bitwise rows. Cost 60–120
agent-min. When: C5. Unblocks: PLE-related KL attribution.

### KU11. Shelf eviction behavior under real prompt diversity
Why: Paris shelf peak 5.13 GB, 0 evictions, one prompt; diverse
prompts touch more experts. Evidence: synthetic tiny-shelf bitwise
(552 misses/549 evictions, output unchanged). Test: multi-prompt
session, shelf sizes 2/4/8 GB, hit-rate + tok/s + bitwise ids vs
resident; gate ids unchanged, hit-rate curve reported. Cost
120–240 agent-min + pod ~$0.20. When: C7 prep. Unblocks: 3450U shelf
sizing, C9 multi-tenant memory.

### KU12. AVX2-only ratio on 3450U
Why: all ratios are AVX-512 EPYC; Jon's target lacks AVX-512/VNNI
and is shelf-bound. Evidence: estimate 1–3 tok/s, unmeasured.
Test: C7 Jon-run paired bench. Cost Jon 30–60 min. When: C7.
Unblocks: whether Qwen4-on-PC is a product or a demo; C8 quant pick.

### KU13. ggml denominator config sensitivity
Why: ratio depends on ggml flags (flash-attn, KV precision, ubatch,
repack, threads); a soft denominator flatters us. Evidence: s733
-fa off/KV-f32/-ub 1 identical on synthetic; real-file sensitivity
unmeasured. Test: ggml config sweep on final/C5 pod, report ratio
vs best-ggml config, not default-only; gate = denominator config
named in every ratio. Cost 60–120 agent-min + pod minutes. When:
final bench + C5. Unblocks: ratio honesty vs Lemonbuds-style claims.

### KU14. Activation-quant KL on hard prompts
Why: C2 Q8 activations match ggml numerics in principle; hard/math
prompts may amplify. Evidence: Paris KL 0.0967 scalar baseline.
Test: C5 KL-by-class before/after C2 flag; gate no class >2×
baseline. Cost inside C5. When: C2 gate + C5. Unblocks: C2 ship
decision, C8 requant headroom.

### KU15. Compiler pin drift (Rattle/Open Rattle)
Why: pin f7dca19eebf4; upstream first tag v0.20.0-rc.1 failed
signing, 0 releases; new compiler could change codegen/proofs.
Evidence: upstream check every 2 days, GO on pin 2026-12-31. Test:
per new artifact: same-bytes check, gate suite + kernel microbench
diff vs pin; gate no identity/KL change, speed delta labelled.
Cost 60–120 agent-min per artifact. When: on upstream trigger.
Unblocks: C10 proof stability, release reproducibility.

## Unknown unknowns — discovery mechanisms

By definition unlistable; instead, mechanisms that surface them,
each with cadence, cost, trigger signal → new board row, and the
class it would have caught. Precedents from this project: u16/i32
split metadata masked by synthetic fixtures (caught only on paid
pod), `taskset -c 0` cpuset assumption, VM balloon holding 6.15 GiB,
host migration EPYC 9D64→7D13 under one label, ggml activation-quant
masquerading as QSA divergence.

| mechanism | cadence | cost | trigger → row | would have caught |
|---|---|---|---|---|
| Differential fuzz vs ggml + s115: random prompts/shapes/quants, teacher-forced KL + argmax | per wave gate + monthly | 120–240 agent-min setup, pod ~$0.20/run | any KL outlier class | s733-class semantics gaps |
| Real-artifact pre-flight: loader `--plan`/header dump on every real file before paid/scarce run; fixtures emit real types | every new file/quant | 15–30 agent-min | plan mismatch | u16/i32 split metadata |
| Topology probe: cores/cpuset/RAM/balloon printed + asserted in every bench/pod script | every run | ~0 (scripted) | label/topology mismatch | taskset cpuset, balloon, host migration |
| Adversarial prompt suite: long, Hebrew/multilingual, code, repeated tokens, empty/whitespace, special-token injection | C5, then per release | 120–240 agent-min | KL/id divergence class | tokenizer/PLE/delta-net edges |
| Soak: long-gen 4k+ tok, multi-prompt session, checkpoint/resume cycles | C6/C9 gates | pod ~$0.30/run | drift, leak, eviction pathology | state drift, shelf leaks |
| Memory-pressure injection: tiny shelf, RSS cap, OOM-adjacent runs, truncated/corrupt GGUF fuzz (bit flips, truncated shards, lying metadata) | C5 + C7 | 120–240 agent-min | crash vs named reject | loader robustness, OOM kills |
| Cross-host matrix: EPYC AVX-512 / Zen3 / Intel / 3450U / ARM synthetic, same gates | per kernel wave | pod ~$0.30/host | host-specific divergence | dispatch-class errors (Zen-gen precedent) |
| Upstream monitoring: llama.cpp qwen4exp + Rattle compiler diff per release/tag | every 2 days (existing) | 15–30 agent-min/check | semantics/codegen change | silent denominator/proof drift |
| External audit: codegraph walk + fresh-agent review of loader/shelf/state code, license scan | per tier | 240–480 agent-min | finding with repro | blind spots ownership hides |
| Failure-mode brainstorm per subsystem (loader/shelf/delta-net/QSA/HC/PLE/head/tokenizer): "how does this silently corrupt output?" | per wave planning | 60–120 agent-min | untested failure mode | class-level, before incidents |
| Telemetry/heartbeat anomalies: shelf hit-rate, RSS, tok/s distributions logged every run, diffed vs last | every pod/Jon run | ~0 scripted | distribution shift | slow regressions no gate names |
| Estimate-vs-actual ledger per wave (agent-min, pod $, ratio) | per wave close | 15 min | 2× miss either way | pricing-model errors (A/B discount) |

Operating rule: any mechanism firing creates a board row with repro
before fix; fixes codify the mechanism into CI/gates so the class
cannot recur silently (fixture-real-types and topology probe are
already codified from Paris lessons).

## Proposed board rows (specs only, numbers unassigned)

- C5 correctness hardening (s736 closure, tokenizer, KL-by-class,
  determinism) — depends s742 + final bench verdict; pod cap Jon
  decision ~$0.60.
- C6 long-context QSA/delta-net — depends C5; pod cap ~$1.50.
- C7 3450U residency + Jon-run bench — depends C5; Jon-min gate.
- C8 quant matrix + qwen35 generality — depends C5; downloads
  Jon-manifest-gated per model.
- C9 serving/speculative — depends C7 numbers.
- C10 proved kernels + release + ARM spike — depends kernel freeze
  (C2/C3); promotion separate Jon decision.
- Standing: unknowns-register review per wave close (KU status +
  discovery-mechanism firings), 30 agent-min/wave.
