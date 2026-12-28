# Lane 8 — Correctness / Quality / Loader / Tokenizer / Sampler / Quant types
Planning only; no downloads.
Base: `origin/main adbfb77` (worktree `llm.rattle-plan-20261228`, read-only for this lane).
Board at plan time: 570 done / 92 todo / 1 doing / 6 blocked (`BOARD-OPEN.md` in this dir).

## 0. Baseline
- Shipped: `engine-v20-vnni`, Qwen3-0.6B Q4_K_M, greedy `gen_sha 6f9867799d6f`.
  Rollback `engine-v19-kvauto-decode2`; kvauto retained. Any bit-identical-stack claim
  must reproduce that sha; any numerics-changing candidate must *declare* it changes it.
- QA: `bench-qa/` 30 prompts greedy gen48, baseline **28/30** (fails cap-australia,
  js-vs-ts), 707 gen tokens, rerun-identical. ±2 = parity band at n=30; beyond = investigate.
  CI subset `tools/check_qa.py` is schema/scorer/stub only — no model in python CI.
- PPL: `bench-perplexity/` 8 public-domain texts, 2,605 scored tokens, aggregate ppl
  30.3212 (f32 KV) / 29.9003 (kvf16, *not* an improvement claim), top1 967/2605,
  teacher-forced top1 agreement 2335/2605. Gettysburg anchor 23.2243 f32 / 21.9530 f16,
  byte-identical score lines used as spot gate (2 texts × KV modes) for later candidates.
  No wikitext number, no ggml ppl cross-check (s164-class restore gated).
- KL: mean **0.0498 vs ggml [VM t1] s430**. DEAD-ENDS #30: **never trim KL outliers** —
  top4 positions = 49.3% of KL mass, flips concentrate there, top4 mean dnll +0.36.
  Every KL report must carry mean + top4-share + flip count (see P8-13).
- Tokenizer: 7,199 texts exact roundtrip, 0 special-id injection, Rattle == Python
  id-for-id on 578 texts, invalid UTF-8 rejected (s207). **No HF/llama.cpp golden ids** —
  roundtrip cannot prove external agreement. `golden_prep.py` + `check_tokenizer_compare.py`
  (10/10 synthetic, CI-pinned) make landing goldens a data drop. By design today: literal
  `<|im_end|>` encodes as ordinary bytes; specials decode to nothing; empty-think ChatML
  is ordinary-text assembly.
- Sampler: `select_topk_masked` exact threshold-select, ties ascending id, active only
  `temp>0, 0<top_k<=256`; seeded-identical in all archive/bench-sampler runs; 1.75–1.81×
  paired temp decode [VM t1] (s321/s352; s365 direction held, magnitude compressed).
  **Gap: no CI gate exercises the engine sampler itself** — `sampler/` 27 oracle tests are
  in CI (82.5s), engine binary is not. Assumes finite logits; NaN temp guarded (s208),
  NaN logits not.
- Loader: strict/optstrict/shapepolicy stack landed in candidate line (duplicate key/name +
  overlapping extents reject s240/6 flips; opt_* wrong-type + unimplemented semantic keys
  reject s276/+11; quantized `ne0%256` shape policy s299/+4; 21 probe flips total, valid
  model bit-identical both KV modes). Reference fuzz: `tools/check_fuzz.py` ALL PASS 0.5s,
  433 GGUF cases (263 parsed / 170 clean-rejected), tokenizer smoke 378 texts.
  Engine fuzz history: 0 crashes s206 (125) + s237 (50). Historical drift class to defend:
  engine loader ≠ both reference loaders (`loader/gguf/gguf_ref.py`,
  `loader/gguf-rattle/gguf_parse.rt`) on duplicates/overlap/opt-typing — first-match-wins.
  Remaining debt is policy (context cap, padding id, v2, head_count_kv omission, bos/eos bound, BOOL, UTF-8 keys, dup specials) — P8-19.
- Blocked, flagged not routed around: **s155 embedding Q6_K row-dequant bench —
  execution-risk gate, Jo go-ahead required** (with s175/s196 class). P8-30 plans its
  correctness oracle only; the bench itself stays blocked until Jo clears it.
- Out of lane / gated elsewhere: Q5_K/Q8_0 *speed* kernels and compact/ternary weights
  are Qwen4-quants lanes; this lane owns only their correctness oracles + quantize
  producers (P8-27..29). Compact/ternary additionally gated on a **new denominator**
  decision (Jo) — no quality claim vs Q4_K_M baseline without it.

## 1. Lemonbuds discipline (quality side)
1. **Speed only on whole-model, minutes-long generate.** Micro/kernel wins are hypotheses
   until a whole-model generate A/B confirms them. This lane supplies the correctness
   half of that A/B (same prompts, same seeds, gen_sha/KL/QA attached to every timing).
2. **KL / top-k agreement vs the original** as the quality currency for any weight/KV/
   numerics change — not ppl alone, not eyeballing samples. Report ranges across prompts,
   not a single mean (their quality tables carry ranges; ours add top4-share per #30).
3. **Interleaved A/B** (ABAB…, same session, loadavg recorded) for any paired claim;
   sequential-block comparisons are labelled contention-suspect.
4. **Synthetic made-up-model checksums without download**: tiny synthetic GGUFs with known
   weights → exact expected logits/checksums. This is how arch shapes (MoE/hybrid/Qwen4)
   get correctness coverage before any real weights exist (P8-20/21), extending the
   `fuzz-gguf/metadata_probes.py` pattern (1 layer, H=256, zero weights, 262-token vocab).
5. **Per-matrix fitted rounding is a quality method, not a free lunch**: if compact/ternary
   lanes adopt Lemonbuds-style fitted rounding, gate = KL vs original per matrix *and*
   whole-model, with the fitted parameters treated as part of the artifact (hash-pinned),
   never silently refit between A and B.
6. **Withdrawn-claims ledger**: killed claims → DEAD-ENDS entry + reopening condition (#30 template).

## 2. Rules for every task below
- Hypotheses written before running (CLAUDE rule 12); exact + paired [VM t1] unless stated;
  bench labels carry machine+threads; never compare across machines.
- Proofs never weakened to make a gate pass. A gate that fails stops the claim, not the proof.
- No downloads in this lane. Anything needing HF/llama.cpp/model files not on disk is
  staged as "data drop ready" + Jo/external-run flag, never invented numbers.
- Estimates: median (p10–p90) agent-minutes, model-adjusted.
- Jo flag: `—` none, `DECIDE` choice needed before/at task, `GATE` execution-risk/promotion.

## 3. Gate matrix — what blocks what
| Gate | Blocks merge | Blocks promotion | Blocks speed/quality claim |
|---|---|---|---|
| Proved-crate tests + transform checks (`check_transforms`, `check_proved_ci`) | YES | YES | YES |
| `check_fuzz.py` 433 + tokenizer-compare 10/10 + `check_qa.py` (python CI) | YES | YES | — |
| Loader probe suite (`metadata_probes.py`, engine binary) | loader-touching PRs | YES | loader claims |
| gen_sha pin `6f9867799d6f` (bit-identical stacks) | YES if claimed identical | YES | YES |
| QA 30 (28/30 baseline, ±2 parity) | numerics PRs: report | YES | quality claims |
| PPL 8-text spot (2 texts byte-identical) / full corpus | numerics PRs: spot | YES full | quality claims |
| KL vs ggml/original (mean+top4-share+flips) | numerics PRs: report | YES | YES — any numerics/quant claim |
| Greedy-diff prompt suite (P8-14) | numerics PRs: report | YES | YES |
| Sampler seeded gen_sha (temp/top-k/top-p) | sampler PRs | YES | sampler speed claims |
| Tokenizer golden vs HF/llama.cpp (P8-01) | tokenizer PRs once landed | YES once landed | tokenizer-compat claims |
| Whole-model minutes-long interleaved A/B | — | YES for speed-motivated promotion | YES — headline speed |
| RSS / load-time budget (mmap, parallel load) | loader PRs: report | YES if regressed >budget | load claims |
| Release QA packet complete (P8-36) | — | YES | YES — public claim |
Merge≠promotion≠claim; a KL regression may merge only unpromoted, unclaimed, and written in its README.

## 4. Waves
- **W0 (now, no Jo input):** P8-05, 08, 11, 13, 15, 17, 22, 24, 33, 35 — harness/gate
  definitions + CI wiring that make every later number trustworthy.
- **W1 (correctness depth):** P8-02, 03, 04, 06, 07, 09, 10, 12, 14, 16, 18, 19, 23, 25.
- **W2 (arch/quant readiness, synthetic-first):** P8-20, 21, 26, 27, 28, 29, 30(oracle), 31, 32.
- **W3 (policy + release):** P8-01(data-drop ready; ext run), 34, 36 + strictness decisions.
Priority P0 = blocks other lanes' claims; P1 = blocks promotion quality; P2 = depth/insurance.

## 5. Tasks — A. Tokenizer & chat template
### P8-01 Golden tokenizer vs HF/llama.cpp (data-drop ready + external run)
W3/P0 · dep: ext run · files: `tokenizer/`, `tools/check_tokenizer_compare.py`, `golden_prep.py`, new `tokenizer/golden/` · map: s633, s376 gap, s164–166 restore class · Jo: GATE(ext run; no download by agent)
Steps: (1) freeze golden corpus spec: the 578 Python-compared texts + 7,199 roundtrip set
sample (stratified: ASCII, code, CJK, emoji/ZWJ, combining marks, RTL/Hebrew, whitespace
runs, numbers, URLs, control chars, invalid-UTF-8 rejects listed separately); (2) emit
`golden_request.json` (texts + our ids + sha256) so an HF `tokenizers` or llama.cpp
`llama-tokenize` run is a pure data drop; (3) comparator already CI-pinned — extend schema
to per-source provenance (tool, version, vocab sha) and reject goldens whose vocab sha ≠
model gguf tokenizer sha; (4) on data arrival: id-for-id diff report, every mismatch
classified (merge-order / byte-fallback / special handling / pre-tokenizer regex).
Hypothesis: ≥99.9% id-for-id on 578; mismatches, if any, concentrate in whitespace/number
pre-tokenization, not merges. Gate: 578/578 exact to claim "HF/llama-compatible"; any
mismatch = claim blocked, mismatch list published in tokenizer README; roundtrip 7,199
unchanged. Kill: vocab sha mismatch → discard drop, do not compare across vocabs.
Est 35m (20–70) excl. ext wait · owner jewel+ext · risk: golden generated with wrong
add-specials setting → spec pins `add_special_tokens=false`, specials tested in P8-03.

### P8-02 Tokenizer adversarial corpus v2 (no external data)
W1/P1 · dep: — · files: `fuzz-tokenizer/`, `tokenizer/` tests · map: s638 byte-fallback2, s637 added-token2 · Jo: —
Steps: generate deterministic corpus (seeded, committed generator): all 256 byte values
singly/in pairs, overlong UTF-8, surrogates encoded as UTF-8, NUL and C0/C1 controls,
BOM variants, 10k-char single token candidates, repeated merge bait (`aaaa…`, ` the the`),
mixed-direction text, mathematical symbols, unassigned codepoints. Assert: roundtrip
exact or clean reject (never silent lossy), no special-id injection from ordinary text,
encode deterministic across runs, decode(encode(x)) stable under re-encode.
Hypothesis: 0 silent-lossy cases; rejects only in invalid-UTF-8 classes already known.
Gate: ≥20,000 cases, 0 crashes, 0 silent-lossy, reject set == declared set exactly.
Kill: any silent-lossy → P0 bug row, tokenizer claims frozen until fixed+regression case.
Est 40m (25–80) · owner jewel · risk: corpus bloat in repo → generator + seed, not blobs.

### P8-03 Special-token handling matrix
W1/P0 · dep: — · files: `tokenizer/`, engine prompt assembly, `docs/` policy note · map: s637 · Jo: DECIDE (policy rows marked *)
Steps: matrix every vocab special × {encode literal, encode specials-allowed, decode id/stream, stop match, prompt assembly}. Pin current behaviour (literal `<|im_end|>`=ordinary bytes; specials decode to nothing), then decide*: (a) `--allow-specials` path? (b) decode-specials debug flag? (c) stop-string vs stop-id precedence. Hypothesis: current behavior is injection-safe (0 specials from
ordinary text across P8-02 corpus) but debugging-hostile. Gate: matrix 100% pinned in
tests; injection count 0; any new flag default-off and gen_sha unchanged with flag off.
Kill: any path where user text yields a special id by default → stop, fix before merge.
Est 45m (30–90) · owner jewel, Jo decides * · risk: chat-template lane assumes opposite
default → decide jointly with P8-04 in one grill.

### P8-04 Chat-template matrix (ChatML + variants, synthetic)
W1/P1 · dep: P8-03 decisions · files: prompt assembly, `bench-qa/` harness option, `docs/` · map: s636 · Jo: DECIDE (template set)
Steps: templates: Qwen3 ChatML (system/no-system, empty-think, think-on), plain completion,
few-shot raw; each × {single turn, multi-turn, tool-result-shaped text, very long system}.
Golden = exact prompt token ids (our tokenizer) committed as fixtures; QA 30 rerun under
ChatML vs current assembly to measure template effect on pass rate (labelled quality-only).
Hypothesis: ChatML assembly changes ≥1 QA answer (template sensitivity at 0.6B) but pass
rate stays within ±2 of 28/30. Gate: fixture ids exact; QA delta reported with flip list;
gen_sha pin unaffected (default assembly unchanged unless Jo promotes template change).
Kill: template requiring special-id injection from user text → redesign, see P8-03.
Est 50m (30–100) · owner jewel · risk: scope creep into serving features — fixtures only.

## 6. Tasks — B. Sampler (quality-only where labelled; speed gates live in bench lanes)
### P8-05 Engine sampler CI gate (close s374 gap, model-free part)
W0/P0 · dep: — · files: `sampler/`, `tools/check_sampler.py` (new), CI python job · map: s634, s374 · Jo: —
Steps: model-free exactness harness driving the *reference* sampler + a needle-logits
fixture set (ties, plateau, single dominant, uniform, ±inf-adjacent finite extremes,
k=1/40/256/257/0, temp→0+, temp large): assert exact selected id sequences under fixed
seeds vs brute-force oracle; wire into python CI with runtime budget ≤30s (oracle suite
already 82.5s — trim/parallelise or split, do not just add). Engine-binary seeded gate
stays manual/Colab-class (needs model) and is specified in P8-06, not faked in CI.
Hypothesis: reference == brute force on 100% fixtures incl. tie-breaking ascending id.
Gate: CI green, added runtime ≤30s, fixture count ≥500 cases. Kill: tie-break divergence
→ sampler speed claims frozen until engine+reference agree.
Est 40m (25–75) · owner jewel · risk: CI time creep — budget enforced in P8-33.

### P8-06 Sampler seeded end-to-end suite (engine binary, manual gate)
W1/P0 · dep: P8-05 · files: `archive/bench-sampler/` successor `bench-sampler2/`, `bench-qa/run_qa.py` extra-args pattern · map: s634, s646(bench lane owns timing) · Jo: —
Steps: fixed prompt set (8 prompts) × {temp 0.7/top-k 40, temp 1.0/top-k 0, temp 0.7/
top-p 0.9, temp 0.7/top-k 256 boundary, greedy control} × seeds {1,42,1337}, gen128.
Record gen_sha per cell; rerun = identical; candidate vs shipped = identical for
bit-identical stacks, divergence list for numerics stacks. Interleave candidate/shipped
ABAB if timing recorded at all (timing not claimed from this suite).
Hypothesis: shipped rerun 120/120 cells identical; top-k boundary k=256 == masked path,
k=257 == fallback path, both seeded-stable. Gate: rerun identity 100%; any cell flip on
rerun = determinism bug, P0. Kill: seed not actually plumbed (same output all seeds at
temp>0) → stop, fix plumbing before any sampler claim.
Est 45m (30–90) incl. model runs [VM t1] · owner jewel · risk: contention inflates wall
time; correctness cells unaffected, loadavg recorded.

### P8-07 Top-p / min-p exactness + tail behaviour
W1/P1 · dep: P8-05 · files: `sampler/`, engine sampler section · map: s655 topp2 · Jo: DECIDE (min-p in scope?)
Steps: oracle tests for nucleus selection: cumulative-mass boundary (exact =p case),
sorted-order ties, p=1.0/0.0/denormal, interaction top-k∘top-p order (which truncates
first — pin it), renormalisation after truncation. If min-p adopted*: same oracle pattern.
Hypothesis: current top-p matches oracle except possibly boundary-inclusion convention;
pin whichever it is, document vs llama.cpp convention. Gate: ≥300 oracle cases exact;
convention documented; seeded suite P8-06 extended with top-p cells unchanged for shipped.
Kill: order-of-truncation ambiguity vs ggml → label outputs non-comparable, do not claim parity.
Est 40m (25–80) · owner jewel · risk: "fixing" convention silently changes gen_sha class —
any change is numerics-changing, needs promotion gate.

### P8-08 Presence/frequency penalty + repetition controls (quality-only, labelled)
W0/P2 · dep: P8-05 · files: `sampler/`, docs · map: new (no board row; propose s6xx refill) · Jo: DECIDE (adopt?)
Steps: spec first: penalty applied pre/post temperature, pre/post top-k mask, window
(prompt+gen vs gen-only), presence (binary) vs frequency (count) vs repeat-penalty
(multiplicative, llama.cpp style). Oracle tests per variant; quality eval only: QA 30 +
long-gen repetition rate (distinct-2-gram ratio, loop incidence) with/without, labelled
QUALITY-ONLY, no speed claim. Hypothesis: presence 0.5 cuts loop incidence on long gen
without QA pass drop >1. Gate: oracle exact ≥200 cases; QA ≥27/30; loop metric reported
with range across 8 prompts. Kill: QA drop ≥3 or oracle ambiguity → do not ship default-on.
Est 55m (35–110) · owner jewel · risk: feature creep — default off unless Jo promotes.

### P8-09 LoopCD / contrastive-decoding evaluation (quality-only, labelled)
W1/P2 · dep: P8-06, P8-14 · files: `bench-qa/`, new `quality-loopcd/` · map: new · Jo: DECIDE (worth compute?)
Steps: evaluate LoopCD-style repetition suppression vs presence penalty (P8-08) vs plain
sampling on: long-gen (gen512) loop incidence, QA 30, ppl-corpus dnll under teacher
forcing where applicable. Cost accounting mandatory: extra forward/logit work per token
stated as ×decode-cost; any adoption is a quality-for-speed trade Jo approves explicitly.
Hypothesis: LoopCD ≥ presence penalty on loop incidence, at ≥1.3× decode cost — i.e.
probably not worth it at 0.6B; test to kill or confirm cheaply. Gate: report with ranges;
adopt only if loop incidence ↓≥50% relative AND QA ≥28/30 AND Jo accepts cost.
Kill: cost >1.5× or QA drop → DEAD-ENDS entry with reopening condition (larger model).
Est 70m (45–140) · owner jewel · risk: research rabbit hole — timebox is the estimate p90.

### P8-10 Sampler numerics edge policy (NaN/Inf logits, temp extremes)
W1/P1 · dep: P8-05 · files: `sampler/`, engine guards (s208 successor) · map: s374 residual · Jo: DECIDE (reject vs sanitise)
Steps: decide + pin: NaN logit, +Inf logit, all -Inf, temp NaN/0/negative/huge (1e30),
top-k > vocab, seed extremes. Options: hard reject with named error (preferred) vs
sanitise-and-continue. Fuzz sampler inputs (10k random logit vectors with injected
non-finite values) asserting no crash, no OOB id, declared behaviour only.
Hypothesis: today NaN logits produce *some* id silently (assumption stated in code).
Gate: 10k fuzz, 0 crashes, behaviour == policy table 100%. Kill: crash/OOB → P0.
Est 35m (20–70) · owner jewel · risk: guard cost in hot path — measure, keep branch predictable.

## 7. Tasks — C. Score / PPL / KL / greedy-diff harnesses
### P8-11 Score harness hardening (`--score` as a contract)
W0/P0 · dep: — · files: engine `--score`, `bench-perplexity/corpus_gate.py` · map: s631 enabler · Jo: —
Steps: pin `--score` output schema (per-token: pos, id, nll, top1 id, top1 prob; summary
line) with schema test; assert score-path logits == decode-path logits on same prefix
(teacher-forcing consistency, exact for f32 KV); document cold-start handling (pos0 NLL
16.66 class) and warmup exclusion option `--score-warmup N` reporting both numbers.
Hypothesis: score/decode logits bit-identical f32; kvf16 differs only via KV numerics.
Gate: schema test in CI (stub), consistency exact on 315-token Gettysburg, warmup numbers
reproduce ppl 23.2243 / 21.12-excl-10. Kill: score≠decode f32 → all ppl/KL history suspect, P0.
Est 40m (25–80) · owner jewel · risk: schema change breaks corpus_logs comparability — version field.

### P8-12 PPL corpus expansion (genres, ranges, no rot)
W1/P1 · dep: P8-11 · files: `bench-perplexity/corpus/`, README · map: s631 · Jo: —
Steps: add public-domain / synthetic genres missing today: code (own repo source, pinned
sha), math/science prose, dialogue, lists/tables, non-English (Hebrew + one more, PD or
synthetic), numbers-heavy text. Target 16 texts / ≥6,000 scored tokens; per-text sha256;
report aggregate + per-genre + range, never aggregate alone. Keep original 8 as frozen
subset for history comparability (aggregate 30.3212 must reproduce exactly).
Hypothesis: genre spread is large (code/numbers ppl ≫ prose); kvf16-class perturbations
stay genre-unbiased (signs mixed). Gate: frozen-8 exact; new corpus baseline published
with per-text table; runtime ≤2× current corpus gate [VM t1]. Kill: any text with
unclear licence → synthetic replacement, no exceptions.
Est 60m (40–120) · owner jewel · risk: corpus becomes the target (overfit gates) — genres
are sanity, KL (P8-13) remains the claim currency.

### P8-13 KL harness v2 (mean + top4-share + flips + ranges, vs original/ggml)
W0/P0 · dep: P8-11 · files: new `bench-kl/`, docs · map: s630, s639, DEAD-ENDS #30 · Jo: —
Steps: standard KL report object: prompt set (≥16 prompts, ≥4 genres, ctx 128–2048),
per-position KL, mean/median/p95/max, **top4-share of KL mass (mandatory, #30)**,
top1 flip count + flip dnll, top-k (k=5/40) overlap, dnll mean±range across prompts.
Modes: candidate-vs-shipped (same weights, numerics delta), candidate-vs-ggml (needs ggml
logits dump — staged, ext/gated like P8-01), f16-vs-f32 KV (s639). Interleaved runs;
loadavg recorded; no trimming, ever — outlier positions listed, not removed.
Hypothesis: s430 mean 0.0498 reproduces within ±10% on overlapping prompts; top4-share
≥30% (concentrated, per #30's 49.3%). Gate: harness self-test (KL(x,x)=0 exact;
KL vs perturbed synthetic matches analytic); report schema enforced by checker script.
Kill: any report missing top4-share/flips → checker rejects, claim invalid.
Est 65m (40–130) · owner jewel · risk: ggml logits unavailable → candidate-vs-shipped
mode still lands; vs-ggml stays staged, labelled.

### P8-14 Greedy-diff prompt suite (flip analysis)
W1/P0 · dep: P8-13 schema · files: new `bench-greedydiff/`, `bench-qa/` · map: s632 · Jo: —
Steps: 64 prompts stratified (fact, math, code, reasoning, creative, non-English, long
ctx), greedy gen128, candidate vs shipped: token agreement %, first-flip position
distribution, flip dnll (was flip near-tie? margin at flip), exact-answer rate. Near-tie
flips (margin <0.1 nat) classified benign-numerics; large-margin flips = investigate.
Hypothesis: bit-identical stacks 100% (64×128); kvf16-class ≈80–90% agreement (QA saw
81.4%) with flips concentrated at small margins. Gate: suite rerun-identical; flip report
mandatory in promotion packet (P8-36). Kill: large-margin flip cluster on one genre →
numerics bug hunt before promotion, not "noise".
Est 55m (35–110) · owner jewel · risk: prompt set rot — frozen + versioned, additions append-only.

### P8-15 QA suite v2 (n=30 → 90, keep frozen subset)
W0/P1 · dep: — · files: `bench-qa/questions.json`, `tools/check_qa.py` · map: s632-adjacent · Jo: —
Steps: add 60 prompts (same categories + code 2→12, reasoning, non-English), no
current-fact questions (rot; qa-bench owns those), expect_any/regex reviewed for
false-positives; frozen original 30 scored separately forever (28/30 anchor). Parity band
recomputed for n=90 (±3 ≈ parity; state binomial reasoning in README).
Hypothesis: shipped scores 82–86/90; category weakness stays code/geography.
Gate: `check_qa.py` schema/scorer green; baseline run published; frozen-30 = 28/30 exact.
Kill: any question whose expected answer is contestable → replace, don't argue.
Est 50m (35–90) · owner jewel · risk: substring scoring gaming — regex for short answers, manual flip review.

### P8-16 Long-context quality (ctx 2k–8k correctness, not speed)
W1/P1 · dep: P8-13, P8-14 · files: `bench-kl/`, `bench-greedydiff/` long set · map: s639-adjacent, kvauto T=4096 · Jo: —
Steps: needle/retrieval + greedy-diff + KL at ctx {512, 2048, 4096, 8192} × KV {f32, f16,
auto}; verify kvauto threshold behaviour at boundary (cap<T vs ≥T) produces declared mode
and quality step is measured, not assumed; RoPE position sanity via retrieval accuracy.
Hypothesis: f16-KV KL grows with ctx; auto switch at 4096 creates measurable but bounded
step (mean KL vs f32 <0.02 at 4096). Gate: retrieval ≥ shipped−1 needle per ctx; KL table
published; boundary mode banner correct 100%. Kill: retrieval collapse at any ctx →
context claims capped at last good ctx in README.
Est 75m (50–150) · owner jewel · risk: wall time at 8k [VM t1] — gen short, score-mode where possible.

## 8. Tasks — D. Loader / GGUF
### P8-17 GGUF fuzz2 (engine-path, mutation + structure)
W0/P0 · dep: — · files: `fuzz-gguf/`, `tools/check_fuzz.py` · map: s650 · Jo: —
Steps: extend beyond s206 single-field mutation: multi-field mutations, truncated files
(every prefix length of tiny GGUF), header count lies, offset/alignment edge arithmetic
(overflow-adjacent u64), tensor data extent vs file size, alignment 1..4096 sweep,
version 1/2/3/4, endian-marker abuse. Engine binary path (not only Python reference) for
a CI-feasible subset; full set manual. Assert: clean reject or correct load, 0 crashes,
0 hangs (timeout per case), error names the field.
Hypothesis: 0 crashes (history s206/s237 clean); new rejects concentrate in count-lie class.
Gate: ≥1,000 cases, 0 crash/hang, reference-vs-engine verdict agreement ≥99% with every
disagreement triaged (drift defence). Kill: crash/hang → P0, loader claims frozen.
Est 70m (45–140) · owner jewel · risk: engine-binary CI cost — subset ≤60s, full manual.

### P8-18 Metadata audit3 (drift hunt: engine vs both references)
W1/P0 · dep: P8-17 · files: `docs/GGUF-METADATA-AUDIT.md` successor, `fuzz-gguf/metadata_probes.py` · map: s651 · Jo: DECIDE (policy rows)
Steps: re-run probe matrix against shipped v20 (audit was v17; stack landed since):
confirm 21 flips hold, then probe *new* surface: keys added by newer converters,
`tokenizer.ggml.*` variants, rope scaling variants, sliding-window variants, file_type
values, chat_template presence/type, padding/bos/eos semantics, duplicate specials.
Each case classified control/must-reject/gap/decide as before; gaps get fix-or-accept
with Jo decision. Hypothesis: 0 regressions of the 21 flips; ≤5 new gap/decide rows.
Gate: probe report published; gap count stated; valid model gen_sha identical.
Kill: any flipped-back strictness (duplicate/overlap accepted) → P0 regression.
Est 60m (40–120) · owner jewel · risk: audit without fix budget — pair with P8-19.

### P8-19 Strictness policy v2 (decide the decide-list, once)
W1/P1 · dep: P8-18 · files: `docs/` policy, loader, probes · map: s651 · Jo: DECIDE (this is the decision task)
Steps: one grill, defaults marked, covering: huge context_length (cap at model max vs
accept), padding_token_id (validate < tokens), GGUF v2 (accept vs require v3),
head_count_kv omission (accept = head_count for converter compat vs hard reject),
bos/eos < tokens (tighten), BOOL ∈{0,1}, UTF-8 keys/names, duplicate special (reject),
unknown keys (accept, forward-compat), known-unimplemented semantic keys (reject by name —
already stack behaviour, confirm), chat_template wrong-type (ignore vs reject).
Implement chosen policy as one transform; probe flips enumerated before/after.
Hypothesis: defaults (tighten semantics, accept compat omissions) flip ≤8 probes, valid
model bit-identical. Gate: policy doc merged; probes match policy 100%; gen_sha pin holds.
Kill: policy flip breaks a real converter output in fixtures → revert that row, document.
Est 55m (35–110) + Jo grill · owner jewel+jo · risk: strictness breaks future Qwen4 files — P8-21 fixtures guard.

### P8-20 Synthetic arch shapes I: dense variants (no download)
W2/P1 · dep: P8-17 fixtures · files: `engine-synth/`, `fuzz-gguf/` generator · map: s635 · Jo: —
Steps: Lemonbuds-style made-up models: synthetic GGUFs with known (seeded) weights across
shape grid {H 256..4096, layers 1..8, heads/kv-heads GQA ratios, head_dim 32..256,
ffn ratios, vocab 262..8192, tied/untied head}; expected logits from Python reference
forward (f64) committed as checksums; engine must match within declared tolerance per
quant type (F32 exact-ish, Q4_K/Q6_K bounded). Includes non-multiple-of-256 shapes to pin
fallback-vs-fast-path memcmp contract (audit P2 shape-policy option b evidence).
Hypothesis: all in-envelope shapes match; out-of-envelope either clean-reject (policy a)
or fallback-match (policy b) — never silent wrong. Gate: ≥40 shape cells, 0 silent-wrong,
tolerance table published. Kill: silent-wrong cell → shape envelope shrinks in docs+loader.
Est 80m (50–160) · owner jewel · risk: Python reference bugs — cross-check vs proved crates where overlapping.

### P8-21 Synthetic arch shapes II: MoE / hybrid / Qwen4-shaped (no download)
W2/P1 · dep: P8-20 · files: `engine-synth/`, loader arch dispatch · map: s635, s656, s657, s658, s659, s654 · Jo: DECIDE (arch priority order)
Steps: synthetic fixtures only: MoE (experts 4..64, top-k routing, shared expert, expert
tensor naming variants), hybrid attention/SSM-shaped metadata (reject-by-name until
implemented — loader must not silently run wrong semantics), Qwen3.5/3.8/4-shaped dense
metadata (dims/tokenizer variants incl. s654 encode path). For each: loader verdict
(accept+correct / clean-reject-named) is the deliverable; forward correctness only where
arch is claimed supported. Hypothesis: today MoE/hybrid files either reject or — the
danger case — load with wrong semantics; audit finds which. Gate: verdict matrix
published; 0 silent-wrong-semantics loads. Kill: silent-wrong → P0 loader fix (reject by
name) before any Qwen4 speed lane claims support. Est 85m (55–170) · owner jewel ·
risk: speculating on unreleased arch details — fixtures labelled synthetic, not compat claims.

### P8-22 mmap zero-copy loader correctness + RSS budget
W0/P0 · dep: — · files: loader, `bench-` load harness · map: s652 · Jo: —
Steps: correctness: mmap path vs read path byte-identical weights (checksum per tensor),
gen_sha identical, truncated/racing file behaviour (file shrinks after mmap → clean error
not SIGBUS crash where feasible; document residual risk honestly), alignment guarantees
per tensor for kernel assumptions. RSS: peak RSS + page-fault count during load+gen128,
cold vs warm cache, stated as budget (e.g. RSS ≤ weights×1.15 + KV + 64MB — set exact
number from first measurement, then enforce). Hypothesis: zero-copy holds (RSS ≈ resident
touched pages, no full copy). Gate: checksums exact; gen_sha pin; RSS within budget or
budget revised with reason. Kill: SIGBUS crash class unhandled → mmap default-off until fixed.
Est 65m (40–130) · owner jewel · risk: VM page-cache noise — repeat ×5, report range.

### P8-23 Parallel load determinism
W1/P1 · dep: P8-22 · files: loader, load harness · map: s653 · Jo: —
Steps: load-threads {1,2,4,8} × 20 reps: tensor checksums, gen_sha, error behaviour on
corrupt tensor mid-file (deterministic error, no partial-load generate), thread-count >
tensors, load during memory pressure (documented, not gated). Race hunt: repeated
load+gen128 loop ≥100 iterations checksum-stable. Hypothesis: fully deterministic;
speedup sublinear, correctness flat. Gate: 100/100 checksum+gen_sha identical; corrupt
case errors 20/20 same message class. Kill: any nondeterminism → parallel load default 1
until root-caused. Est 50m (30–100) · owner jewel · risk: heisenbug — loop count is the gate, not eyeballing.

### P8-24 Loader error-message contract
W0/P2 · dep: P8-19 policy · files: loader, `fuzz-gguf/` assertions · map: s651-adjacent · Jo: —
Steps: every reject path names {field/key, expected, got}; snapshot-test messages for the
probe suite; no raw offsets-only errors for semantic rejects. Hypothesis: ≥90% of rejects
already name the field; remainder enumerated. Gate: snapshot suite green; new reject
paths must add snapshot (CI check). Kill: none (quality-of-life; never blocks promotion alone).
Est 35m (20–70) · owner jewel · risk: message churn breaking snapshot consumers — version note.

## 9. Tasks — E. Quant types: oracles + producers (speed kernels are other lanes)
### P8-25 Quant oracle framework (dequant reference, all types)
W1/P0 · dep: — · files: `kernels/ref/`, `proof-q8quant/` pattern · map: s32 enabler · Jo: —
Steps: one oracle harness: for each type {Q4_K, Q6_K, Q5_K, Q8_0, F16, BF16, F32} —
Python f64 dequant reference, block-layout fixtures (min/max/zero/denormal scales,
all-same, alternating extremes, random seeded), engine/kernel dequant compared exact
(F-types) or ≤0.5 ulp of f32 result (K-quants, state bound per type). Fixtures generated,
seeded, committed as generator. Hypothesis: Q4_K/Q6_K shipped paths exact vs oracle;
new types land oracle-first. Gate: ≥10k blocks/type, 0 bound violations; harness reused
by P8-27..29 (no per-type bespoke tests). Kill: bound violation in shipped type → P0.
Est 60m (40–120) · owner jewel · risk: oracle encodes same misreading as kernel — derive
layout from GGUF spec text independently, cite lines in fixture README.

### P8-26 Q6_K correctness depth (asm kernel oracle; s32)
W2/P1 · dep: P8-25 · files: `kernels/`, engine Q6_K sites (head/embed) · map: s32 · Jo: GATE(foreign/asm trust per s121 class)
Steps: maddubs asm kernel vs oracle: dot-product exactness bounds (integer accumulation
exactness, saturation behaviour), row shapes {1024, 3072, vocab rows}, adversarial
activations (amax outliers — cf. DEAD-ENDS #8 K-outlier lesson). Proof obligations listed
before code: what is proved, what is tested, what is trusted (foreign-code verdict limit).
Hypothesis: integer path exact; error only from activation quantisation, bounded+stated.
Gate: oracle bound holds ≥10k rows; gen_sha unchanged if bit-identical claimed, else KL
gate P8-13. Kill: saturation reachable with real activations → kernel redesign, not clamp-and-hope.
Est 75m (50–150) · owner jewel · risk: asm trust decision is Jo's — oracle work proceeds regardless.

### P8-27 Q5_K oracle + quantize producer
W2/P1 · dep: P8-25 · files: `kernels/ref/`, producer tooling, loader type table · map: Qwen4-quants lane dependency · Jo: —
Steps: dequant oracle (P8-25 pattern); quantize producer F32→Q5_K (round-to-nearest
baseline; fitted-rounding variant behind flag, parameters hash-pinned per §1.5);
roundtrip error stats per matrix class (attn/ffn/embed/head) on synthetic + shipped-model
weights already on disk; loader accepts Q5_K by name with shape policy. Whole-model gate
staged: synthetic-model KL vs F32 original. Hypothesis: Q5_K roundtrip KL < Q4_K at same
matrices (more bits, sanity direction). Gate: oracle exact-bound; producer deterministic
(same input → same bytes, sha pinned); KL report schema-complete. Kill: producer
nondeterminism → no quant claims from it. Est 80m (50–160) · owner jewel · risk: producer
quality ≠ kernel speed — lanes must not conflate; label every number.

### P8-28 Q8_0 oracle + quantize producer (+ activation-quant contract)
W2/P1 · dep: P8-25 · files: `kernels/ref/`, `proof-q8quant/` · map: Qwen4-quants dependency · Jo: —
Steps: as P8-27 for Q8_0, plus activation-side Q8 quantisation contract (per-block scale,
amax handling, outlier behaviour) since Q8_0 weights usually pair with Q8 activations;
error bound composed weight×activation stated analytically and tested. Hypothesis:
composed bound holds with ≥2× margin on real activations. Gate: oracle + producer
determinism + bound test ≥10k blocks. Kill: bound margin <1× on real data → activation
scheme redesign (per-channel etc.), DEAD-ENDS entry. Est 70m (45–140) · owner jewel ·
risk: duplicate of proof-q8quant scope — reuse, extend, don't fork.

### P8-29 Embed/head quant asymmetry study (quality-only)
W2/P1 · dep: P8-13, P8-27/28 producers · files: `bench-kl/`, producer tooling · map: s155-adjacent (not the bench) · Jo: DECIDE (adopt asymmetry?)
Steps: shipped model is Q4_K_M (mixed types per tensor already); study deliberate
asymmetry: embed Q6_K/Q8_0 vs Q4_K, head Q6_K vs Q8_0 vs Q4_K, norms F32 (fixed) —
quality only: KL vs shipped, QA 30, greedy-diff flips, size delta. No speed claim (embed
speed is s155, blocked). Hypothesis: head precision moves KL more per byte than embed
(head touches every logit). Gate: KL table with top4-share; adopt only if KL ↓≥20%
relative at ≤5% size ↑, or size ↓≥10% at KL ↑≤5% — Jo picks direction. Kill: neither
threshold met → keep symmetric, publish table, close. Est 85m (55–170) · owner jewel ·
risk: requantising shipped weights compounds error vs original F32 — state denominator
explicitly (vs Q4_K_M shipped, not vs F32 original; cf. compact/ternary gate).

### P8-30 s155 embedding Q6_K: oracle ready, bench BLOCKED (flag)
W2/P1 · dep: P8-25, P8-26 · files: `kernels/ref/`, bench harness staged · map: **s155 blocked** · Jo: **GATE — execution-risk go-ahead required**
Steps (allowed now): row-dequant oracle for embedding lookup (single-row Q6_K dequant vs
reference, exact bound), harness staged so bench is one command after clearance, hypothesis
pre-registered (embed lookup share of decode at ctx128; expected gain range). Steps NOT
taken: running the blocked bench path or planning around the gate silently. Gate (oracle):
≥10k rows bound holds. Kill: oracle bound fails → bench moot until fixed. Est 30m (20–60)
oracle-only · owner jewel · risk: none if gate respected; flag repeated in every status
until Jo clears or closes s155.

### P8-31 Compact/ternary quality gate definition (denominator first)
W2/P2 · dep: P8-13, P8-27 · files: `docs/` gate spec · map: Qwen4-quants gated lane · Jo: **DECIDE — new denominator**
Steps: define, before any compact/ternary kernel work claims quality: denominator options
(a) vs F32 original, (b) vs Q4_K_M shipped, (c) vs equal-bytes Q4_K/Q5_K mix; per-matrix
fitted-rounding disclosure (parameters, fitting set, hash); KL/top-k vs original
whole-model + per-matrix; QA/greedy-diff floors; size accounting incl. scales/codebooks.
Hypothesis: equal-bytes (c) is the only honest headline; (a) is the science number.
Gate: spec merged + Jo denominator choice recorded; no compact/ternary quality claim
valid without citing spec version. Kill: lane proceeds without denominator → claims
withdrawn per §1.6. Est 40m (25–80) + Jo decision · owner jewel+jo · risk: spec written
after results exist = rationalisation; hence W2-early, before results.

### P8-32 Numerics policy (f32/f16/bf16/FTZ decision points)
W2/P1 · dep: P8-13, P8-16 · files: `docs/NUMERICS.md` (new), engine flags · map: s639 · Jo: DECIDE (defaults)
Steps: enumerate every numerics decision point: KV dtype (f32/f16/auto T=4096), activation
dtype, accumulation dtype per kernel, softmax f32 (proved scope), RoPE f32, FTZ/DAZ
(compiler flags + MXCSR), FMA contraction, bf16 anywhere (propose: nowhere without gate).
For each: current setting, alternatives, quality evidence (KL), speed owner lane, default.
FTZ specifically: test denormal-heavy synthetic (tiny activations) correctness + timing
labelled. Hypothesis: FTZ on/off is gen_sha-visible on denormal cases, invisible on real
prompts. Gate: policy doc complete; each default has KL evidence or explicit "untested"
label; flag flips are numerics-changing class. Kill: undocumented numerics flag found in
engine → document or remove before promotion. Est 60m (40–120) · owner jewel · risk:
policy doc rots — CI grep for new flags vs doc (P8-33).

## 10. Tasks — F. Regression gates & release
### P8-33 CI gate suite definition (exact list + runtime budget)
W0/P0 · dep: P8-05, P8-17 subset · files: `.github/workflows/ci.yml`, `tools/check_*.py`, `docs/` · map: s196-adjacent (notebook check blocked class — flag, don't bypass) · Jo: —
Steps: publish the exact merge-gate list with per-check runtime budget and total budget
(python job ≤10 min, proved job as-is): check_fuzz (433), tokenizer_compare (10/10),
check_qa, check_sampler (P8-05, ≤30s), check_transforms, check_proved_ci, check_links,
check_notebook, check_producers, check_promotion_prep, dispatch/threadpool audits;
model-needing gates listed as manual with owner+cadence, not silently absent. Add
flag-vs-NUMERICS.md grep (P8-32) and gate-schema checker (P8-13). Hypothesis: current CI
already ≤ budget; additions fit with sampler trim. Gate: budget table in docs; CI green
within budget ×1.2; any check removal requires DEAD-ENDS-style justification. Kill: budget
blown → split jobs, never drop correctness checks for speed. Est 50m (35–100) · owner
jewel · risk: s196 notebook-validation execution-risk gate — this task defines, does not run blocked paths.

### P8-34 Promotion gate checklist (machine-checkable)
W3/P0 · dep: P8-13, 14, 33 · files: `tools/check_promotion_prep.py`, `docs/` · map: promotion process · Jo: GATE (promotion is Jo's call)
Steps: encode §3 promotion column as checklist artifact: gen_sha or declared-numerics,
QA frozen-30 + v2, PPL full corpus, KL report schema-complete, greedy-diff flips,
sampler seeded suite, loader probes, RSS/load budget, whole-model interleaved A/B for
speed-motivated promotions, rollback pointer named, notebook rule-11 currency.
Checker validates packet completeness, humans judge numbers. Hypothesis: last promotion
(v20) packet would pass retroactively except KL top4-share (pre-#30) — verify, publish gaps.
Gate: checker + retro-check published. Kill: packet incomplete → promotion blocked, no exceptions.
Est 45m (30–90) · owner jewel · risk: checklist theatre — every item must link evidence file+sha.

### P8-35 Withdrawn-claims / dead-ends hygiene for quality
W0/P2 · dep: — · files: `docs/DEAD-ENDS.md` · map: #30 template · Jo: —
Steps: audit quality-adjacent dead-ends for reopening conditions; add template (claim,
evidence, why withdrawn, reopening condition, date); backfill any quality claim withdrawn
in READMEs but not ledgered. Hypothesis: ≤3 backfills. Gate: template + audit note merged.
Kill: none. Est 25m (15–50) · owner jewel · risk: ledger becomes graveyard nobody reads — link from gate matrix.

### P8-36 Release QA packet (per release, exact contents)
W3/P0 · dep: P8-34 · files: `docs/releases/` packet template · map: release process · Jo: GATE (sign-off)
Steps: packet = shipped pointer + gen_sha, QA (frozen+v2) tables, PPL corpus table, KL
report, greedy-diff summary, sampler seeded summary, loader probe summary, tokenizer
status (golden landed? exact counts), RSS/load numbers, known-limitations list (context
cap, arch support verdicts from P8-21, strictness policy version), rollback instructions,
bench labels [machine+threads] on every number, ranges not point claims. Template +
filled example from v20 retro-packet. Hypothesis: v20 retro-packet completable from
existing evidence except items P8-13/14 formalise. Gate: template merged; next promotion
ships packet or doesn't ship. Kill: missing section → release claim blocked (§3).
Est 40m (25–80) · owner jewel · risk: packet written after announcement — order enforced by P8-34 checker.

## 11. Sequencing & totals
Critical path: P8-11 → P8-13 → P8-14/16 → P8-34 → P8-36 (claim trust chain);
P8-05 → P8-06/07 (sampler); P8-17 → P8-18 → P8-19 (loader policy);
P8-25 → P8-26/27/28 → P8-29 (quant); P8-20 → P8-21 (arch). P8-01/P8-30/P8-31 wait on
external/Jo gates by design — everything else proceeds without them.
Totals: 36 tasks, median sum ≈ 1,925m (~32h agent time), p10–p90 ≈ 20–58h. W0 subset
(P8-05,08,11,13,15,17,22,24,33,35) median ≈ 460m and unblocks every other lane's claims.
Board mapping summary: s630→P8-13, s631→P8-11/12, s632→P8-14/15, s633→P8-01,
s634→P8-05/06, s635→P8-20/21, s636→P8-04, s637→P8-03, s638→P8-02, s639→P8-13/16/32,
s650→P8-17, s651→P8-18/19/24, s652→P8-22, s653→P8-23, s654→P8-21, s655→P8-07,
s656–s659→P8-21, s32→P8-26, s155→P8-30 (BLOCKED, flagged), s196→P8-33 (define only).
New rows needed: P8-08, P8-09, P8-10, P8-25, P8-29, P8-31, P8-32, P8-34, P8-36.

## 12. Jo decisions queued (one grill, defaults marked)
1. Special-token policy flags (P8-03) + template set (P8-04). Default: injection-safe
   current behaviour, flags default-off, ChatML fixture set as listed.
2. Sampler additions: min-p (P8-07), presence/frequency (P8-08), LoopCD eval (P8-09).
   Default: evaluate all, ship none default-on without promotion gate.
3. Strictness policy rows (P8-19). Default: tighten semantics, accept compat omissions.
4. Arch priority MoE vs hybrid vs Qwen4-dense (P8-21). Default: verdict matrix all, forward only dense.
5. Embed/head asymmetry direction (P8-29). Default: study only, no adoption pre-table.
6. Compact/ternary denominator (P8-31). Default: equal-bytes headline, vs-original science.
7. Numerics defaults incl. FTZ (P8-32). Default: current settings, documented, FTZ measured not assumed.
8. **s155 execution-risk clearance (P8-30)** — separate from grill; bench stays blocked until explicit go-ahead.
