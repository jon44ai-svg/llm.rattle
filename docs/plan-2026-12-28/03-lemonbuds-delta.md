# Lane 3/10 — Lemonbuds fresh delta vs s453 (llm.rattle planning, 2026-12-28)

Planning only. No upstream code cloned/executed, no weights downloaded.
Sources read 2026-12-28 ~14:42 IST via web fetch: Lemonbuds/CPU-llms
default branch `claude/project-thread-0kdzxa` @ `600d54a` (crawled
12:40 UTC): `README.md`, `docs/methods.md`, `docs/dead-ends.md`,
`docs/results.md`, `engines/ternary/README.md`,
`engines/ternary/qwen4/README.md`, `patches/glimmer-x86/README.md`;
HF card Lemonbuds/T-Qwen4-35B-A3B-CPU-LLMs (no weights on card).
Local: worktree `llm.rattle-plan-20261228` @ origin/main `adbfb77`
read-only; `docs/CPU-LLMS-IDEAS.md` (s453), `docs/DEAD-ENDS.md`
(entries 1–30, s546 update), `STATUS.md`, BOARD-OPEN (570 done /
92 todo / 1 doing / 6 blocked).

Local state this delta is priced against (changed since s453):
shipped `engine-v20-vnni`, foreign-C VNNI **UNPROVED**, Jo-approved
2026-12-28, rollback decode2, gen_sha `6f9867799d6f`. Paired vs
kvauto [GH Actions t1]: pp 2.2151× / decode 0.9854× (measured
dispatch keeps portable decode); vs ggml pp 0.67–0.86 / decode
~0.65–1.10 across runners (runner variance dominates; quotable
claim is vs kvauto). So: **prefill gap much smaller, decode at
parity-ish, Qwen4 authorized** (s442 download/validate; s659
loader2). s453 ranked against pp 0.538 / decode 0.773 [VM t1] —
that denominator is gone. Every upstream tok/s below is an
upstream label (model/machine/quant), never a local prediction.

## 1. What is NEW since the s453 map

s453 (hypotheses 2026-12-28 00:45 IST) ranked 18 ideas from
methods #1–#15. Upstream has since added/expanded, in methods.md
order of claimed effect:

1. **methods #13b — layer-stretch prefill for MoE** (28 Dec,
   `pass()` in `engines/ternary/qwen4/qwen4.cpp`; qwen4 #16):
   up to 8,192 tokens go through one layer together before the
   next layer starts; first half of layer in 512-token pieces,
   then every expert serves all tokens that routed to it.
   Expert fetched from disk once per 8,192 tokens (1.0 MB/token
   vs 7.3 at 512-chunks, 4.4 GB RAM). Upstream label: reading
   104→444 tok/s at 4.4 GB, 0.7 GB/s disk; 330–344 behind
   131,671 ctx; even all-in-RAM 430–437→455 (+5%, expert weight
   unpack amortized over 128 vs 16 tokens/expert). Same bits.
   Sub-forms: next-layer expert prefetch at ≥80% predicted
   (disk-ahead, cancellable), equal-split tail stretches
   (8,791 = 2×~4,400 not 8,192+599), expert-answer batching
   ~2,048 (token,expert) pairs overlapped with scatter-add.
   **This is the single biggest delta**: s453 #10 treated the
   shelf as decode-memory design; stretch makes MoE *prefill*
   disk-insensitive and is exact.
2. **methods #13c — KV on disk, LRU groups in RAM** (27 Dec,
   `engines/ternary/qwen4/far.h`; qwen4 #15): attention KV
   groups (4 KB/group-of-4) in an unnamed temp file, RAM holds
   last-used groups (32,768-token worth), short selector keys
   stay resident, misses batch-read (24 threads; disk IOPS is
   the limit: 80k 4KB/s @8 thr, 148k @32 upstream) before use.
   Same bits. Label: behind 131,671 ctx at 5.3 GB, story
   8.9→15.2 tok/s. Frees RAM for experts — a *memory-arbitrage*
   form, not a KV-compression form.
3. **methods #13d — late/preferred experts** (`--late`,
   `--prefer 0.2`, off by default; `qwen4/flow.h`, `shelf.h`;
   qwen4 #14): decode waits only for top-2 experts; late
   experts compute on arrival and join one sub-layer later;
   resident experts get +0.2 router-score bonus (weights still
   from original scores). **Changes words, nondeterministic
   run-to-run** (depends on timing/cache state). Label: 4.4 GB
   story 33→39.8, code 33→51.5 tok/s; loss Δ −0.0005±0.0030
   (Qwen4), +0.01/1.02 (Flash Next); argmax flips 5.5%.
4. **methods #16 — IQ2/IQ3 GGUF kernels without repack**
   (`patches/glimmer-x86`, MIT llama.cpp patch): two forms.
   (a) *From-file*: codebook indices of 64 groups through one
   table lookup giving first weights of all groups, then
   second…; instead of unscrambling weights, **sort the 256
   inputs once per matrix**; positions share opened weights.
   (b) *Opened*: exact values widened to 4-bit (6-bit for
   2-bit formats), **16 rows side-by-side, all inputs of one
   scale in one lane**, integer accumulation, scale once.
   Plus q8 attention: 64 keys unpacked once for all
   heads×positions (vs llama.cpp per head×position: 128×
   redundant unpack at 16 heads×8 pos), drop positions
   e^30 below max. Labels (Glimmer UD-IQ2_XXS, Xeon AMX
   4 vCPU): 2.6× from-file / 3.6× opened short ctx, 5–6×
   behind 127,377 ctx; Qwen3-0.6B UD-IQ2_XXS llama-bench
   35→67 tok/s opened. Exact-integer checked (624,780 outputs,
   0 wrong); KL vs llama.cpp 0.0037–0.0041 ≈ batch-size noise.
5. **Shelf refinements with numbers** (methods #13 expanded;
   qwen4 #11): eviction by P(needed)/layers-until-reuse
   (replay: 663/511/324 MB/pass read at 2.2/3.5/6 GB expert
   RAM vs LRU 844/613/366, oracle 449/315/179); probabilistic
   early reads gated at P≥45% (Qwen4) / 60% (Flash), capped by
   disk bandwidth budget (whole-request −7/−4/−2% at
   0.7/1.4/2.5 GB/s); lossless packed experts 13.5% smaller
   (`packed.h`, >50% ternary zeros), auto-selected only if
   measured disk <1 GB/s (fast disk: +20% time — measured
   disk-speed dispatch); dynamic RAM repartition experts↔KV↔
   buffers per pass (1,468 vs 1,280 expert slots after a
   405-token prompt); guesser-layer experts get own 6% shelf;
   reader-thread wake discipline (work-stealing readiness
   flag on the slot, not per-reader state; macOS deadline
   QoS 0.5ms→0.02ms reader start).
6. **Flash Next 126B** as second MoE instance (48 layers,
   512 experts, top-10; 69–71 GB disk, 7–11 GB RAM, story
   12.4/code 13.0 upstream server label) + `checks/replay.cpp`
   synthetic replay harness: fake weights, real routing trace,
   predicts real speed within 8% upstream — a *bench-without-
   download* form s453 #18 only gestured at.
7. **AVX2/ARM duo/triple forms** (27 Dec, qwen4 #13,
   `forms.h`, `inkling/duo.h`): kernel form sized to lookup
   width — 16-entry lookup ⇒ pairs of 5-value weights (25
   combos, 13 unsigned) instead of triples; products
   0.51–0.58× time on M1 Max; sums re-rounded to 8-bit
   (error 1.3%→1.8–2.0%, loss Δ +0.0017±0.0026 n.s.).
   Consequence: **"same bits everywhere" (methods #12) is now
   two rounding groups** (AVX-512±AMX / ARM+AVX2) since 27 Dec.
8. **Inkling sampled attention + echo + paced streams**
   (26 Dec, ternary #3/#7/#9): sample form ported to second
   model (attn 37→21 ms/pass behind 131k); echo copy in
   Inkling (68–74 vs 49–58 tok/s edit tasks); paced
   4-page-turn line requests extended to experts/attention
   (`panels.h`, 16 KB ahead): Inkling story 22.9→25.6/27.2,
   code 35.2→40.6/41.7 same words; Qwen4 ≤4% (noise).
9. **M3 study + Hebrew GGUF** (25–26 Dec, `results/glimmer-m3`,
   HF LemonGlimmer-Hebrew-30B): IQ2 optimization helped 2 of 3
   files, slowed 1; newer compiler 1.20× held-out slices
   (component only); draft shortlist component-only; Hebrew
   Split GGUF = vocab-split head (20,195 rows Q4_0 + 181,853
   rows Q2_K, order restored pre-sampling) — a *static*
   head-bytes form distinct from glance.
10. **Lemon Twist** (4th rounding, aimed at original's own
    words; KL 64.1 vs Zest 68.9 vs INT4 71.0 ×1000 conv. set;
    long-ctx 16.2 vs Zest 15.8 — no gain) and cache-repair
    hardened numbers (methods #9b: 100/101 sure answers same
    at 16k; sentence-into-126k first answer 3.5–9 s vs
    8–45 min reread; large cuts: 1-in-5/6 sure answers flip).

## 2. What changed in numbers/forms; what s453 got wrong or stale

- **Denominator stale (biggest)**: s453 ranks 1–3 assumed pp
  0.54/decode 0.77. Post-VNNI, prefill matmat is no longer
  the 2× hole; remaining pp gap (0.67–0.86 vs ggml, runner-
  dependent) and decode parity reprice everything: pure
  prefill-movement (s453 #1) drops unless profile shows
  epilogue/resid share *grew* post-VNNI (plausible: matmat
  shrank, movement didn't — must measure, not assume);
  verify-pass cost and decode bytes/token rise.
- **Glance survivor count wrong**: s453 #12 "~110 rows
  upstream". Actual: Qwen4 ~3,700/248,320 survive (allowance
  3; 0/6,624 top-20 misses), Inkling 442 (sampled, with
  guesser shortlist) / 1,680 (greedy) rows fully computed.
  Also s453 "Qwen3-0.6B head share far smaller" is dubious:
  tied head 151,936×1,024 Q6_K ≈ 128 MB of a ~400 MB Q4_K_M
  file ≈ 30% of decode bytes — share is *not* the blocker;
  DEAD-ENDS #15 is (sketch pass compute ≈ dense, 1.05–1.11×
  paired [VM t1]). Correct the rationale, keep the verdict.
- **Expert shelf under-scoped**: s453 #10 = one gated design
  row. Now four separable forms (#13 shelf, #13b stretch,
  #13c KV-disk, #13d late/prefer) with different exactness:
  13/13b/13c same-bits, 13d approximate+nondeterministic.
  With Qwen4 authorized (s442), this family moves from
  "design when it lands" to the critical path for any Qwen4
  product claim — but still zero effect on dense Qwen3 gaps.
- **Draft/MTP form changed**: Qwen4 guesser is the model's
  own MTP layer (newer revision c93e56b), vocab-restricted
  (81,920 frequent + ≤4,096 in-context), **odds recalibrated**
  on self-generated text (claimed 94% → actual 67–76% far
  ahead; recalibration +6–9% code, same words), guess count
  by measured pass/position cost (`Pace`), known-random-draw
  guessing (ternary #8: guesser sees seed/position/word
  randoms, exact under sampling). s453 #4 "real draft gated"
  stands, but the gate arithmetic changed: DEAD-ENDS #10
  verify c(4)≈4.2 row-lane, ≈2.94 vs VNNI decode denominator,
  break-even α≈0.73. Upstream α is model/workload-specific;
  nothing transfers until measured on our denominator.
- **Tuple kernels: upstream dead-end added** — partial-sum
  tables for IQ2/IQ3 counted ≥32 scattered loads/256 weights
  + 16× sign table vs 9–18 cycles lookup: not built
  (`docs/dead-ends.md`). Tuple form survives only where the
  alphabet is tiny (ternary/quint) or lookup width matches
  (duo on 16-entry). Q4_K/Q6_K alphabets don't qualify;
  s453 #2's surviving form (quiet rerun + VNNI dot) is now
  partially *done* — VNNI shipped; tuple lane should close
  except the input-sort/opened-rows form of #16 (below).
- **Paced streams challenged locally**: s453 #14 DEAD #5;
  s546 records prefetch-touch micro 1.06–1.17 paired
  [VM t1 contended], engine bench owed. Upstream panels form
  (16 KB ahead, 4 pages in turn) is a *different schedule*
  than tested distances; reopen only via that owed bench.
- **Same-bits claim weakened upstream** (two rounding groups,
  §1.7) and **branch/licence facts**: default branch is
  `claude/project-thread-0kdzxa`, not `main` (s453 cited
  "main as crawled"); repo now has `LICENSE` + `NOTICE`
  (Apache-2.0). s453's "this repo has no LICENSE/NOTICE"
  referred to llm.rattle — still true locally, still owed
  before any port (see §6).
- **Numbers that moved**: Inkling 20–29/25–35 → 28–29/46–48
  (26 Dec changes); Qwen4 long-ctx 41.7/43.6 → 46.1/47.2;
  reading 215–247 short-doc vs 444 stretch/low-RAM (different
  conditions — do not splice); AVX2 story/code 30.5/43.2 and
  AVX512-noAMX 44.3/69.9/133 are *instruction-off* labels on
  the AMX server, pre-27-Dec expert forms for AVX2/ARM.
  llama.cpp comparisons remain different-file (1-bit UD-IQ1_S
  for Qwen4, ternary unreadable by llama.cpp) — denominator
  warning in s453 H6 fully stands.
- **s453 #18 bench discipline**: upstream added raw-run logs
  (`results/runs`, incl. which numbers have *no* log),
  interleaved-turns reporting, and replay-without-download.
  Local equivalents exist (bench-fair6, s430 KL, s432); the
  replay harness is the one genuinely new transfer.

## 3. Re-ranked applicability table (post-VNNI)

Rank = expected north-star movement per unit risk on *our*
denominators (dense Qwen3-0.6B Q4_K_M pp/decode vs ggml;
Qwen4 only where s442 makes it a product surface). "Form that
survives" names the exact variant not closed by DEAD-ENDS.

| # | Idea (upstream cite) | Local surface | Surviving form / dead-end check | Expected local effect (arithmetic or why unpriceable) | Gate |
|---|---|---|---|---|---|
| 1 | Few-positions-one-reading + input-sort/opened-rows (methods #16, ternary #5 `panels.h`) | Verify pass (k=2–8), small-T prefill, decode-adjacent matmat | Unpack weight once in register, multiply all positions; sort activations once per matrix instead of unscrambling weights. Not DEAD #21 (wider portable tile n8/n16, register pressure) if positions share one unpack and accumulators stay ≤n4-equivalent; not DEAD #7 slim repack (no layout shrink) | Verify c(4) 4.2→? ; every 0.5 off c(4) lowers draft break-even α by ~0.06 (α* solves (1-α^5)/(1-α)=c). Unpriceable until micro: Q4_K unpack share at T=4 unknown post-VNNI | Micro paired c(k) k=2,4,8 [VM t1] exact; integrate only if c(4)≤2.2 (DEAD #10 reopen) or pp128 +≥3% |
| 2 | Prefill movement diet, repriced (ternary #4) | pp128/512 epilogue+resid | Position-major NT stores, skip writer-only last-layer work far from prompt end, gate+up co-located products-only. DEAD #13 row-major epilogue, #16 resid blocking, #22 epilogue fusion, #2/#3 fusions — NT-store + skip-logits forms untested | If post-VNNI movement share is s and diet halves it: gain ≈ s/2/(1−s/2); s=6%→3.1%, s=2%→1.0% (kill). s unknown — profile is the task | Profile share first; proceed only if epilogue+resid+logits ≥4% of pp512; then paired pp bit-identical ≥1.03 |
| 3 | Multi-accumulator ILP audit (ternary #2/#8, qwen4 #8/#10 `beat.h`) | vnni_prefill.c, portable decode, attention | Independent accumulator rotation, operand one step ahead, fixed tile order. No dead-end; s284 4-acc proved kernel is the proved analogue (doing) | Upstream tile-order 58–75→33–40 ticks/product (AMX label, not transferable). Local: latency-bound fraction unknown; cap claim at micro ≥1.03 | Disasm + micro paired [VM t1] exact; else close |
| 4 | MoE stretch + shelf + KV-disk (methods #13/13b/13c, qwen4 #11/#15/#16) | Qwen4 (s442/s659) prefill+decode under RAM cap | Exact forms only; eviction P/reuse-distance, early-read P≥45% + disk-budget cap, packed-form disk-speed dispatch, stretch with equal tail split. No local dead-end (MoE unbuilt; DEAD #29 heap top-k — use insertion) | Zero on dense north star. On Qwen4: unpriceable pre-download; upstream labels 4.3× low-RAM reading, shelf replay −21% disk bytes vs LRU. Local price = replay sim on synthetic routing first | Synthetic-shape replay harness + byte budget before download-dependent code; same-bits vs in-RAM reference |
| 5 | Calibrated MTP/Pace + known-random guessing (methods #1, ternary #6/#8, qwen4 #5) | Qwen4 decode; dense only if a draft exists | Recalibrate guesser odds on self-generated text, guess count from measured c(k), guess the *draw* not the argmax. DEAD #10 prompt-lookup stays dead; copy/echo DEAD via s426/s427 gate | Tokens/pass =(1-α^{k+1})/(1-α); at c(4)=2.94 need α≥0.73; at c(4)=2.2, α≥0.62. α unmeasured locally — unpriceable | Measured α on target model/workload > break-even for then-current c(k), exact-output check incl. sampling |
| 6 | Prefix/session reuse promotion (methods #15) | Repeated-prompt wall clock | Already candidate s424 (4.97× turn-2 paired contended), s612 integrate row open. Exact form only | Zero cold pp/tg. Wall-clock only; price = session workload share, Jo's call | Promotion decision; exactness = gen_sha unchanged turn-2 |
| 7 | Per-dim q8 KV + f16 tail (methods #6) | Long-ctx attention bytes | s422 prototype form exactly. DEAD #8 per-row, #9 kchan128 speed, #25 f16-tail wrong-end; f32 K-head hybrid (s610) is sibling | Bytes/token ↓ ~2× vs f16 at ctx≥4k; speed unproven (DEAD #9 form was 0.87–0.92×). Price only under stated ctx/RAM target | KL/ppl vs f16 + paired ctx4k [VM t1]; flag-only |
| 8 | Barrier-free stages (methods #8, ternary #10) | t2+ threading under contention | ~1000 stages, idle thread recomputes late lot, first finisher wins, slot-owned readiness. DEAD #11 dispatch-count (0.09% step) — this is straggler insurance, not dispatch | Fair t1: 0. Contended/quota t2+: upstream +50% beside busy program (label). Local value = VM steal insurance; unpriceable fair | Unquota'd t4 fair bench (s446-class) + contended paired; exact, duplicate-work priced |
| 9 | Q8-attention unpack-once (methods #16 search form) | Long-ctx attention, all heads×positions | 64 keys unpacked once, meet all queries; e^30 drop. DEAD #14 exact slab reuse (0.70–0.81×), #24 online softmax — unpack-once is different axis (redundancy across heads) | Redundancy factor = heads×positions sharing KV (GQA group×T); at ctx1k attention share small ⇒ ~0; ctx≥8k priceable from profile | Profile attn share at target ctx first; KL vs exact + paired |
| 10 | Cache save/load exact + repair approximate (methods #9/#9b) | Session, long ctx | Split contract: save/load exact (ship first), repair flag-only with refresh + sure-answer flip rate reported. No dead-end | Zero pp/tg. Upstream seconds-vs-minutes at 126k (label). Local ctx targets ≪126k ⇒ value deferred | Exact round-trip gen_sha; repair only with flip-rate gate ≤ upstream 1/101 @16k-class |
| 11 | Sampled long-ctx attention (methods #7, ternary #9) | ctx≫4k attention | 4-bit key halves, ~547/131k sampled, inverse-odds, heavy hitters exact, scrambled fixed randoms. DEAD #14/#5 neighbouring | Irrelevant ≤ctx4k. Upstream loss +0.002±0.0014 prose (label); adversarial-text caveat mandatory | Stated long-ctx target + KL/loss gate vs exact; never default |
| 12 | Replay-without-download bench (qwen4 Flash `checks/replay.cpp`) | Qwen4/MoE planning, shelf tuning | Synthetic weights + recorded/synthetic routing trace, disk-read pattern real. Extends s453 #18 | No speed; de-risks #4 sizing before 20+ GB download. Upstream within 8% of real (label) | Replay vs real within stated band once s442 file lands |
| 13 | Measured-dispatch discipline (packed-form disk probe; duo-vs-triple by lookup width; tile_rows) | All kernels | Dispatch on measured machine/disk property, per-machine, never widest-first. DEAD #12 widest-first VNNI is the local proof this matters | Avoids known 0.47×-class streaming mistakes (DEAD #12); gain = avoided loss | Dispatch table measured per machine class, labelled |
| 14 | Vocab-split head (Hebrew Split GGUF) | Decode head bytes, static | Frequent rows high-precision, rare rows low, order restored. Distinct from DEAD #15 glance (dynamic prune) | Head ≈30% decode bytes; splitting half the rows to ~2-bit saves ≤~10% bytes/token *if* quality holds — but changes weights ⇒ new-quant labelling, KL gate; not a fair ggml ratio | Jo decision (new quant) + KL vs original (s430 harness) |
| 15 | Same-bits checksum harness (methods #12) | Correctness/proof | One gen_sha across machines/threads/batch sizes; note upstream now two rounding groups — we can be stricter | No speed. Protects every claim above | CI checksum matrix; divergence = fail |

## 4. Ideas NOT to take, and why

- **Ternary/3-bit weights as the speed claim** (methods #2/#5,
  Lemon Drop/Zest/Twist): changes the denominator — different
  weights vs ggml Q4_K_M is not "faster engine". Legitimate
  only as a labelled new quant with KL-vs-original gate
  (s453 #15 stands). Also Qwen3.8/Flash-Next weights are
  outside Jo's Qwen4 authorization fence; do not download.
- **AMX / Apple matrix-unit paths** (ternary #4 tiles,
  qwen4 #12 `halves.h`): hardware absent on VM/Actions/phone
  targets; foreign-C trust already spent on VNNI (UNPROVED,
  deletable). Tile-order/ILP *principle* transfers (#3 above),
  tile instructions do not.
- **Glance / probabilistic head search** (methods #10/#14):
  DEAD #15 locally (1.05–1.11× paired [VM t1]); upstream win
  needs 248k vocab + 355 MB head + guesser shortlist seeding
  the bound; our head is ~128 MB and sketch compute, not
  bytes, binds. Reopen only per DEAD #15 condition
  (bit-packed popcount sketch cheaper than dense Q6 head).
- **Late/preferred experts as default** (methods #13d):
  approximate *and nondeterministic* — breaks gen_sha
  identity, proof story, and paired-bench reproducibility.
  At most a labelled opt-in flag after exact shelf works;
  never in a north-star number.
- **Sampled attention / cache repair / LoopCD / presence
  penalty as defaults**: approximate or model-specific
  quality shaping; each needs its own KL/flip gate and
  opt-in flag. Proof contracts must not silently absorb
  them (cf. FTZ/denormal: qwen4 #10, local proof crates
  assume gradual underflow — FTZ needs proof-contract
  decision, not a flag flip).
- **Entropy-coded weights, layer/hidden-unit skipping,
  draft trees 31/63, sleeping barriers, partial-sum IQ
  tables**: upstream dead ends, consistent with local
  DEAD #5/#10/#11; do not re-derive.
- **Many-requests serving** (methods #11): aggregate tok/s
  must never be quoted vs single-user ggml; out of scope
  until serving is a stated goal.
- **Copying upstream code**: reimplement from mechanism +
  citation (§6). `patches/` is MIT llama.cpp-derived — porting
  it imports MIT notice + ggml lineage into a proved-engine
  repo for zero north-star gain; the *forms* (#16 input-sort,
  opened-rows, unpack-once attention) are the transfer.

## 5. Task list P3-xx

Waves: W1 = price/profile (cheap, kills or unlocks), W2 = build
behind gate, W3 = Qwen4/product. Estimates: median (p10–p90)
agent-hours, hypotheses pre-registered per CLAUDE rule 12 on
every row; paired labelled benches [VM t1] unless stated;
exact = gen_sha `6f9867799d6f` unchanged. Owner: J=Jewel lane,
Q=Quill/other agent, Jo=decision.

| ID | Task (wave/pri) | Depends | Files (new/own) | Steps | Hypothesis | Gate / kill | Est h | Own | Risk | Existing row |
|---|---|---|---|---|---|---|---|---|---|---|
| P3-01 | Post-VNNI pp/decode share profile (W1/P0) | — | `perf-share-postvnni/` | Profile pp128/512 + decode shipped v20: matmat/epilogue/resid/logits/attn/quant shares, quiet | Movement share grew as matmat shrank (≥4% pp512) | Kill P3-03/04 if movement <4%; publish shares either way | 2 (1–4) | J | Contention noise; use paired/quiet | s581 Q6 roofline, s640/641 |
| P3-02 | Verify c(k) micro, panels form (W1/P0) | P3-01 | `perf-verify-panels/` | Micro T=1,2,4,8 matmat: shipped vs unpack-once-share-positions vs input-sort; exact | c(4) ≤2.6 achievable (from 4.2 row-lane / 2.94 VNNI-denom) | Integrate only c(4)≤2.2 paired; kill if ≥3.2 | 6 (3–12) | J | DEAD #21 register pressure repeats | DEAD #10, s427 |
| P3-03 | NT-store position-major epilogue (W2/P1) | P3-01≥4% | engine candidate dir | Position-major writes past cache for pp epilogue; lane=row kept | pp512 +≥3% paired, exact | Kill <1.03 paired or any gen_sha drift | 6 (3–14) | Q | DEAD #13/#22 forms creep back | s567/s569 parked |
| P3-04 | Skip writer-only last-layer work in pp (W2/P1) | P3-01 | engine candidate | Far from prompt end: last layer emits K/V only, no logits/guesser; final chunk full | pp512 gain = logits share from P3-01 ±0.5% | Kill if gain <1% or session/prefix interaction breaks exactness | 4 (2–8) | Q | Prefix-reuse boundary bugs | s612 |
| P3-05 | ILP/accumulator audit vnni+portable (W1/P1) | — | `perf-ilp-audit/` | Disasm hot loops; count independent chains; micro rotation variant | ≥1 loop latency-bound, micro ≥1.03 exact | Kill per-loop <1.03; no engine change on spec | 4 (2–8) | J | Foreign-C edit widens UNPROVED surface | s284 doing, s285 |
| P3-06 | Prefetch-touch engine bench, panels schedule (W1/P2) | — | `perf-prefetch-engine/` | Owed s546 bench: touch +1024B, 16KB-ahead 4-page-turn form; disasm codegen survival; quiet | Engine paired >1.02 exact (micro was 1.06–1.17 contended) | Kill ≤1.02 quiet → DEAD #5 stands final | 3 (2–6) | Q | Win was contention artefact | s585, DEAD #5 |
| P3-07 | Qwen4 synthetic replay + shelf byte budget (W1/P0 for Qwen4) | s442 auth (have) | `perf-qwen4-replay/` | Fake-weight replay: routing trace synthetic Zipf+locality; simulate shelf eviction P/reuse vs LRU, stretch chunk sizes, KV-disk groups; RAM/disk budgets | Replay predicts disk MB/token within 15% band stated pre-download | No download-dependent code until budget + same-bits reference design reviewed | 8 (4–16) | J | Synthetic routing ≠ real; band must be honest | s442, s659, s656 |
| P3-08 | MoE stretch prefill design+proto (W3/P1) | P3-07, s442 file | `engine-qwen4/` candidate | Layer-stretch scheduler, equal tail split, expert batching ~2048 pairs, disk-ahead ≥80% cancellable | Low-RAM pp ≥2× chunked-512 at same RAM cap, same bits | Kill if same-bits vs in-RAM fails or RAM cap exceeded | 24 (12–48) | J+Q | DeltaNet state ordering; huge surface | s657/s659 loader |
| P3-09 | Expert shelf exact (W3/P1) | P3-07/08 | `engine-qwen4/shelf` | P/reuse eviction, early-read P≥45% + bandwidth cap, packed form + disk-speed dispatch, dynamic RAM repartition | Disk MB/token −≥15% vs LRU replay+real, same words | Kill if words differ at any RAM cap (exactness is the product) | 20 (10–40) | Q | Reader-thread wake bugs; nondeterminism leaks | s656 MoE cache2 |
| P3-10 | KV-on-disk groups (W3/P2) | P3-09 | `engine-qwen4/far` | Temp-file KV groups, resident selector keys, batched miss reads, guesser KV resident | Behind-ctx decode +≥20% at fixed RAM cap, same bits | Kill if IOPS-bound below RAM-KV at target ctx | 12 (6–24) | Q | Temp-file lifecycle/SIGBUS-class faults | s614 longctx RSS |
| P3-11 | MTP odds recalibration harness (W2/P1) | P3-02, Qwen4 file | `perf-mtp-calib/` | Measure α by depth/workload; recalibrate on self-generated text; Pace guess-count from measured c(k); known-random draw guessing | α > break-even for measured c(4) on code workload | Kill speculation lane if α ≤ break-even −0.05; DEAD #10 stands | 10 (5–20) | J | α workload-specific; sampling exactness subtle | s427, DEAD #10 |
| P3-12 | Prefix/session promotion pack (W2/P2) | Jo decision | session API | Turn-2 exactness suite, eviction policy, docs; promote s424 candidate | Turn-2 pp ≥4× paired quiet, gen_sha identical | Kill promotion if exactness suite <100% | 6 (3–12) | Q | Cache invalidation correctness | s612 |
| P3-13 | q8tail flag decision bench (W2/P2) | ctx target from Jo | `--kv q8tail` candidate | KL/ppl vs f16 + paired ctx4k speed/RSS, s422 form | RSS −≥40% ctx4k, KL within s430-class band | Flag-only; kill if speed <0.95× f16 at ctx4k | 6 (3–12) | Q | DEAD #9 speed form repeats | s610/s611/s613 |
| P3-14 | Barrier-free stages proto t2/t4 (W2/P2) | t4 bench access | `perf-stages/` | Stage/lot decomposition, recompute-on-idle, slot readiness; contended + fair paired | Contended +≥15%, fair ≥0.99×, exact | Kill if fair <0.99 or duplicate work >5% | 12 (6–24) | Q | Complexity vs DEAD #11 reality | s590–s599 threading |
| P3-15 | Q8-attention unpack-once pricing (W1/P2) | P3-01 attn share | `perf-attn-unpackonce/` | Micro ctx4k/8k: per-head vs unpack-once-all-queries, e^30 drop | ≥1.2× attn micro at ctx8k, KL≈0 | Kill if attn share × gain <2% engine | 5 (3–10) | J | DEAD #14/#24 adjacency | s567/s598/s604 |
| P3-16 | Context save/load exact (W3/P2) | P3-12 | session persist | Serialize KV+state, versioned, checksum; load = gen_sha identical continuation | Round-trip exact at ctx4k, load ≪ re-prefill | Kill repair (P3-17) dependency if format unstable | 8 (4–16) | Q | Format churn; partial-write corruption | s612 |
| P3-17 | Cache repair flag-only (W3/P3) | P3-16, Jo | `perf-cache-repair/` | Attention-note invalidation estimate, refresh policy, sure-answer flip measurement | Flip rate ≤1% sure answers at ctx16k-class, first-answer ≥10× vs reread | Never default; kill if flips >2% | 16 (8–32) | J | Approximate vs proof story; adversarial edits | — new |
| P3-18 | Sampled attention spike (W3/P3) | ctx target, Jo | `perf-attn-sample/` | 4-bit halves, inverse-odds sample, heavy-hitter exact, scrambled randoms | Loss Δ ≤+0.003 prose vs exact at ctx≥32k, attn ≥1.5× | Kill without stated ctx≥32k target | 12 (6–24) | Q | Adversarial text vs fixed randoms | s420/s614 |
| P3-19 | Same-bits CI checksum matrix (W1/P1) | — | CI + `checks/` | gen_sha across t1/t2, batch sizes, vnni on/off, machines available | All identical; divergence fails CI | — (infrastructure; kill only if flaky >1%) | 4 (2–8) | J | Runner variance masquerading as divergence | s620–s629 proved |
| P3-20 | Attribution/NOTICE landing (W1/P0) | Jo ok | `LICENSE`, `NOTICE`, docs | Add Apache-2.0 text + NOTICE per §6 before any Lemonbuds-derived code lands; citation template in experiment dirs | Licence position auditable in-repo | Blocks P3-02/08/09 code landing until done | 1 (0.5–2) | J | Choosing repo licence is Jo's call | s453 H5 |

Sequencing: W1 = P3-01/02/05/06/07/15/19/20 (parallel,
~38 median agent-h, mostly kill-or-unlock). W2 gated on W1
numbers. W3 gated on s442 file + P3-07 budget. Nothing here
reopens a DEAD-ENDS entry without its stated reopen condition
measured; P3-02/P3-06 are exactly those measurements.

## 6. Attribution plan + citation-per-experiment template

Licence position (primary sources, read 2026-12-28): upstream
code Apache-2.0 (`LICENSE`, `NOTICE`, README "The code is
under the Apache License 2.0"); no weights in repo, models
keep makers' licences (TernaryNet T-Qwen4 Apache-2.0,
PrismML Bonsai Apache-2.0, Flash Next Qwen Community 1.0 —
fence: not authorized here); `patches/` MIT (llama.cpp/ggml
lineage, notice in upstream `NOTICE`); corsix/amx MIT credit
for Apple matrix-unit knowledge. HF card Apache-2.0, no
weights on card.

Rules for llm.rattle:
1. **Reimplement, don't port** (default): mechanism described
   in own words + citation line (template below) in the
   experiment dir and PR. No NOTICE obligation is triggered
   by an idea, but citation is mandatory house style (s453).
2. **If code is ever copied/adapted** (needs Jo approval +
   foreign-code trust decision, cf. VNNI UNPROVED precedent):
   Apache-2.0 §4 — include licence text, retain copyright/
   attribution notices, mark changed files, reproduce
   upstream `NOTICE` attributions in our `NOTICE`; MIT
   notice additionally if anything derives from `patches/`.
   llm.rattle currently has no `LICENSE`/`NOTICE` — P3-20
   lands them first; repo licence choice is Jo's.
3. **Weights**: idea ≠ licence. Qwen4 file only under s442
   authorization + its own licence; ternary files are a
   different quant/denominator and need separate Jo call.
4. Upstream numbers always quoted with model/machine/quant
   label and "upstream label, not local prediction".

Template (paste into experiment README, fill every field):

```markdown
## Inspiration / attribution
- Source: Lemonbuds/CPU-llms, <path> (e.g. docs/methods.md #13b;
  engines/ternary/qwen4/README.md #16), branch
  claude/project-thread-0kdzxa @ <commit>, read <date>.
  https://github.com/Lemonbuds/CPU-llms
- Mechanism (own words): <one paragraph, no copied text/code>
- Form taken / form rejected: <variant> / <dead-end form + DEAD-ENDS #>
- Code copied? No — reimplemented. (If yes: files, licence,
  NOTICE entries added, Jo approval ref.)
- Upstream label (not a prediction): <tok/s, model, machine, quant>
- Local hypothesis + gate: <pre-registered, paired, machine+threads>
- Result vs gate: <paired ratio, exactness gen_sha, verdict>
```

## 7. Hypotheses checked (this lane)

- Biggest delta is MoE stretch/shelf/KV-disk exact family +
  methods #16 forms, not a new dense kernel: held — dense
  transfers are repricings (verify c(k), movement share)
  of s453 ranks 1–3 under the post-VNNI denominator.
- s453 verdicts mostly stand; its rationale/numbers stale in
  glance survivors, head share, branch, shelf scope: held
  (§2). No DEAD-ENDS entry is reopened by upstream evidence
  alone; two owed measurements (P3-02 c(k), P3-06 prefetch)
  are the reopen tests.
- Top transfer: P3-02 verify-pass panels/input-sort form —
  it prices speculation, small-T prefill, and Qwen4 MTP in
  one micro, and is the only upstream form aimed at our
  current bottleneck (c(4)≈2.94–4.2) rather than theirs
  (ternary bytes/token).

## Appendix A. Upstream numbers, labelled (never local predictions)

All Lemonbuds/CPU-llms @ `600d54a`, read 2026-12-28. "Server"
= 4 vCPU Xeon AMX, 16 GB, shared (speed varies ~⅓ quiet/busy
upstream's own warning). Ternary weights throughout unless
stated; llama.cpp arms are different files (ternary unreadable
by llama.cpp).

| Claim | Label |
|---|---|
| Qwen4 story 38–44, code 55–70, reading 215–247 tok/s | T-Qwen4-35B-A3B ternary, server AMX; llama.cpp 6.9/7.2/41 on 1-bit UD-IQ1_S file |
| AVX512-noAMX 44.3/69.9/133; AVX2 30.5/43.2/75–82 | Same server, instructions switched off; AVX2/ARM numbers pre-27-Dec expert forms |
| M1 Max 55 story, 75–83 code, 183–185 reading | All experts in RAM, beside other programs |
| Behind 131,671 ctx: 46–47 tok/s; doc read 7.5 min | Server; story 29–47, code 49–67 |
| Experts on disk, 5.5 GB RAM mode | Same words bit-identical; speed disk-dependent |
| Early reads + packed experts: 13.0→15.8 tok/s @4.8 GB, 0.7 GB/s disk | 9 texts ×128 tok; fast disk gain ~2%, packed form alone +20% time on fast disk |
| Stretch reading 104→444 tok/s @4.4 GB; 330–344 behind 131,671 | 8,192-token doc, 0.7 GB/s disk, same scores to last bit |
| KV-on-disk 8.9→15.2 story behind 131,671 @5.3 GB | One run each, same words |
| Late+prefer 33→39.8 story, 33→51.5 code @4.4 GB | Words change, nondeterministic; loss Δ −0.0005±0.0030 |
| Embedding/ngram table 21.8→11.5 GB (8→4 bit) | Loss +0.0005±0.0033; table stays on disk, rows prefetched |
| MTP guesser: 27-value rounding, odds recalibrated | Verified output unchanged; +6–9% code vs uncalibrated |
| IQ patch 2.6×/3.6× short, 5–6× behind 127,377 ctx | Glimmer UD-IQ2_XXS in llama.cpp b13550, server; Qwen3-0.6B IQ2 llama-bench 35→67 |
| Cache repair: sentence into 126k, first answer 3.5–9 s | vs 8–45 min reread; 100/101 sure answers same @16k |
| Flash Next 126B: 12.4 story/13.0 code @11 GB | Server, 2 GB/s disk; 69–71 GB on disk |
| Glance: head step 8–11→2–3 ms/pass; ~3,700/248,320 rows survive | Inkling/Qwen4, guesser shortlist seeded |

## Appendix B. Break-even arithmetic used in §3/§5

Speculation: tokens/pass at acceptance α, k guesses =
(1−α^{k+1})/(1−α); speculation pays iff that exceeds verify
cost c(k) in decode-step units. k=4: c=4.2 (row-lane,
DEAD #10) ⇒ α*≈0.85; c=2.94 (vs VNNI decode denominator)
⇒ α*≈0.73; c=2.2 (DEAD #10 reopen gate) ⇒ α*≈0.62;
c=1.8 ⇒ α*≈0.52. Hence P3-02 (cut c) and P3-11 (measure α)
are jointly necessary; neither alone reopens speculation.
Copy/echo drafting is the same equation with workload α —
s426 measured it NO-GO; upstream 1.3× edit-reply label does
not change local α.

Movement diet: gain = 1/(1−s·r) − 1 for movement share s
reduced by fraction r. s=2%,r=½ ⇒ +1.0% (kill); s=4% ⇒
+2.0%; s=6% ⇒ +3.1%; s=10% ⇒ +5.3%. P3-01 exists because
post-VNNI s is unmeasured: matmat pp time fell ~2.2× vs
kvauto [GH Actions t1 paired], so a movement component that
was 3% of pp512 could now be ~6% without changing at all.

Shelf: upstream replay disk reads/pass 663/511/324 MB at
2.2/3.5/6 GB expert RAM vs LRU 844/613/366 (−21/−17/−11%)
vs oracle 449/315/179 — eviction policy captures roughly
half the LRU→oracle gap. P3-07 gate (−15% vs LRU) sits
inside that band; claiming oracle-class numbers pre-download
would be padding.

Stretch: disk bytes/token for experts falls as chunk size
grows because routing coverage saturates (512 tokens already
touch ~⅔ of experts/layer upstream); 512→8,192 cut expert
disk traffic 7.3→1.0 MB/token at 4.4 GB upstream. The exact
knee is routing-distribution-dependent — P3-07 simulates it
rather than importing 8,192 as a constant. Equal tail split
matters only when prompt length mod stretch is small; it is
free to implement and exact, so it is in P3-08 by default.

Head bytes: Qwen3-0.6B tied head 151,936×1,024; Q6_K
≈0.82 B/weight ⇒ ~128 MB/token read vs ~400 MB whole file.
Glance sketch 1 bit/weight ⇒ ~19 MB + survivors. Bytes say
win, DEAD #15 measurement says lose (sketch compute-bound,
1.05–1.11× paired [VM t1]) — measurement governs; the
arithmetic only corrects s453's "head share far smaller"
rationale and defines the reopen test (sketch must beat the
dense Q6 kernel's *time*, not its bytes).

## Appendix C. Dedupe map vs open board (92 todo)

Already covered, do not duplicate: threading s590–s599
(P3-14 is the straggler form, distinct from dispatch rows);
fusion s600–s609 (P3-03/04 are movement/skip forms, not
fusions — DEAD #2/#3); KV s610–s619 (P3-13/P3-10 distinct
forms); proved s620–s629 (P3-19 complements); bench
s640–s649 (P3-01 profile is new post-VNNI); loader
s650–s659 (P3-07/08/09 build on s442/s656/s659, not
duplicates); parked quiet rows s561–s587 (P3-06 is the owed
engine bench for s585-class prefetch). Blocked s38/s42/
s155/s175/s196/s209 untouched by this lane. Doing s284
(4-acc proved kernel) is the proved analogue of P3-05 —
coordinate, don't fork.

## Appendix D. Risks and open questions for Jo

1. **Qwen4 product vs dense north star**: P3-07–P3-11 only
   pay if Qwen4-35B-A3B under a RAM cap is a stated product
   surface; on the dense ggml ratio they are exactly zero.
   Wave ordering above assumes W1 dense pricing first either
   way; Jo's call moves W3 up or parks it behind s442.
2. **Foreign-code surface growth**: shipped VNNI is UNPROVED
   and deletable when upstream Rattle lands the surface.
   P3-05 edits that surface; P3-08/09 must not grow a second
   unproved foreign-C island without the same explicit trust
   decision + deletion trigger.
3. **Approximate-mode creep**: late/prefer experts, sampled
   attention, cache repair, vocab-split head each arrive
   with upstream "no loss measured" labels. Local rule
   proposed: opt-in flag + KL/flip gate + never in headline
   numbers + gen_sha contract stated per mode. Without that
   rule, paired benches stop being reproducible.
4. **Upstream velocity**: methods table gained four rows
   (13b/13c/13d/16) in ~36 hours; this delta has a shelf
   life of days. Re-fetch before W3 starts; cite commit in
   every experiment (template §6) so staleness is visible.
5. **Licence landing (P3-20)** blocks code, not planning:
   repo `LICENSE`/`NOTICE` choice is Jo's; until then
   reimplement-with-citation only.
