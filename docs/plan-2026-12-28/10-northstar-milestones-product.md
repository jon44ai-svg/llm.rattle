# Lane 10 — North-star math, milestones, product/API, risk (llm.rattle)

Planning only, 2026-12-28. Base: worktree `llm.rattle-plan-20261228`, origin/main
`adbfb77`, read-only except this file. Shipped `engine-v20-vnni`, Qwen3-0.6B
Q4_K_M, greedy pp128/gen128 `gen_sha 6f9867799d6f`, rollback
`engine-v19-kvauto-decode2`. Board snapshot 570 done / 92 todo / 1 doing /
6 blocked (`BOARD-OPEN.md`); doing=s284 (proved vpdpbusd landed, 4-accumulator
unroll remains), blocked=s38 s42 s155 s175 s196 s209. North star, unchanged:
**Qwen faster than ggml on comparable hardware/model/quant/threads, proofs
never weakened, foreign-C unproved and labelled, promotion is Jo's call,
hypotheses pre-registered, paired labelled benches only, archive rule 13 for
every new experiment dir.** This lane does not re-plan kernel internals (lanes
1–9 own those); it prices the gap, sequences releases, and plans the product
surface Lemonbuds' CPU-llms shows is missing here: one-command setup, chat,
effort/memory knobs, a speed-check command, honest model cards, results CSVs,
licence clarity (https://github.com/Lemonbuds/CPU-llms,
https://huggingface.co/Lemonbuds/T-Qwen4-35B-A3B-CPU-LLMs; local map
`docs/CPU-LLMS-IDEAS.md`, esp. ranks 15–18).

## 0. Evidence anchors (only quotable numbers)

| Anchor | Label | Paired ratio vs ggml | Inverse = gain still needed |
|---|---|---:|---:|
| kvauto pre-VNNI, bench-fair6 | [VM t1] pp128/dec | 0.5382 / 0.7734 | **1.858× / 1.293×** |
| kvauto pp512 (s411) | [VM t1] | 0.5227 / tg 0.6695 | 1.913× / 1.494× |
| v20-vnni vs kvauto (promotion evidence) | [GH Actions t1] 2 runs | pp 2.2151×, dec 0.9854× (vs kvauto, not ggml) | — |
| v20-vnni vs ggml, EPYC run 52243628725 | [GH Actions t1] | 0.8584 / 0.6512 | **1.165× / 1.536×** |
| v20-vnni vs ggml, Intel Xeon run 52248069045 | [GH Actions t1] | 0.6686 / 1.097 | **1.496× / 0.912× (already >1)** |
| decode2 vs kvauto (s457, quiet) | [VM t1] | pp 0.9825×, dec 1.0639× | — |
| threaded2 vs ggml (v17-era) | [VM t2] | 0.468 / 0.867 | 2.137× / 1.153× (stale, quota-capped) |

Three warnings govern everything below. (1) **Do not chain ratios across
machines.** Naively chaining [VM t1] 0.5382 × decode2 0.9825 × VNNI 2.2151 =
1.171 pp would claim prefill already beats ggml; direct [GH Actions t1]
measurement says 0.67–0.86. The chain is invalid (different ggml backend —
AVX-512/VNNI on Actions vs zen4 build on VM — different steal, different
dispatch). It is shown only to forbid it. Decode chaining (0.7734×1.0639×
0.9854=0.811, need 1.233×) is equally unquotable, merely less obviously wrong.
(2) **Runner variance is currently larger than most levers.** Same shipped
binary family, same t1: pp ratio swings 0.669↔0.858 (1.28× spread), decode
0.651↔1.097 (1.68× spread) between Xeon and EPYC runners. Any single-run
"north star reached" claim today would be a coin flip dressed as a result.
(3) ggml decode in llama-bench is depth-0 while engine decode is ctx
128–254 (engine handicapped); fixing the comparison (matched depth) helps
the ratio honestly but is a *measurement* gain, not an engine gain — label it
as such wherever used.

## A. North-star arithmetic

### A1. Gains still needed, by reading of the variance

"Needed" = multiplicative gain on the shipped engine, same machine/model/
quant/threads, to reach ratio 1.00; add ~5% headroom (target 1.05) before
claiming, because a 1.00±0.03 result is not a claim, it is a tie.

| Reading | pp ratio assumed | pp gain to 1.00 / 1.05 | dec ratio assumed | dec gain to 1.00 / 1.05 |
|---|---:|---:|---:|---:|
| Conservative (worst direct run per axis: Xeon pp, EPYC dec) | 0.6686 | **1.496 / 1.570** | 0.6512 | **1.536 / 1.612** |
| Central (geometric mean of the 2 Actions runs) | 0.7576 | **1.320 / 1.386** | 0.8452 | **1.183 / 1.242** |
| Optimistic (best direct run per axis: EPYC pp, Xeon dec) | 0.8584 | 1.165 / 1.223 | 1.097 | 0.912 / 0.957 (done, if it reproduces) |
| [VM t1] pre-VNNI baseline (for VM-local planning only) | 0.5382 | 1.858 / 1.951 | 0.7734 | 1.293 / 1.358 |

Per machine class, what this means:

- **[GH Actions t1] Xeon-class (AVX-512+VNNI ggml):** prefill is the wall
  (1.50×), decode may already be at parity — *if* dispatch keeps choosing
  portable decode where VNNI decode loses (0.9854× vs kvauto paired is the
  quotable VNNI-decode number; `--vnni auto` exists precisely because VNNI
  decode is not a free win). Planning target: pp +50%, dec +0–10% insurance.
- **[GH Actions t1] EPYC-class:** prefill close (1.17×), decode is the wall
  (1.54×). A lever plan that only fixes prefill "wins" on Xeon and loses on
  EPYC. **North star must be declared per machine class, or on a named
  reference machine Jo picks — never as one global ratio.** Default proposal:
  reference = one pinned, repeatable machine (DO ephemeral c-4-intel fra1 if
  Jo funds it, else [VM t1] quiet + Actions as secondary), with other classes
  reported as a matrix, not averaged away.
- **[VM t1] (quota ~1.5 shared CPUs, steal-prone):** only paired same-window
  ratios quotable; absolutes are not. VM is for *relative lever screening*
  (candidate vs shipped, interleaved), Actions/DO for *ggml-ratio claims*.
  Mixing the two roles is how false claims happen.
- **[VM t2/t4] / unquota'd multicore:** no current shipped-vs-ggml t4 number
  exists; v17-era [VM t2] 0.468/0.867 is stale and quota-capped (ggml t2/t1
  scaled 1.38× pp, engine-threaded2 1.23× — both strangled). Threading is
  therefore an *unpriced* lever: it could be the largest remaining multiplier
  on real 4-core hardware (Lemonbuds' headline numbers are 4-vCPU) or a
  false-sharing/sync tax. It must be measured on unquota'd hardware before
  any t4 claim; VM t4 numbers would be fiction.
- **Phone (realme, Mali-G68, ARM):** no ggml-comparable number at all;
  s179/s209 parked/blocked. Phone is a product/feel target, not a north-star
  axis, until a paired llama.cpp-on-same-phone bench exists. Do not let phone
  work borrow north-star justification.
- **Long ctx (≥4k) / pp512–pp1024:** pp ratio worsens with prompt size
  (0.538 pp128 → 0.523 pp512 [VM t1] pre-VNNI; tg 0.67 at depth). Attention/
  KV share grows; `--kv auto` f16 (T=4096) and q8tail (rank 7, s422/s611)
  are byte levers whose speed value is unmeasured at ctx4k (s420 parked).
  A pp128-only win that inverts at pp1024/ctx4k is a narrow win — claim it
  narrowly or not at all.

### A2. Sensitivity: what moves the ratio besides engine speed

| Knob | Direction / size (evidence or mechanism) | Planning consequence |
|---|---|---|
| Runner class (Xeon↔EPYC) | pp 1.28×, dec 1.68× spread observed | ≥3 runs/class or pinned machine for any claim; report class matrix |
| Threads t1→t4 | unknown shipped; ggml scales well unquota'd | measure both engines same t; never engine-t4 vs ggml-t1 |
| pp size 128→512→1024 | ratio −3% pp128→512 pre-VNNI; attention share ↑ | gate every prefill lever at pp128 **and** pp512 |
| Decode depth 0→128→2048 | ggml depth-0 handicap flatters ggml; KV bytes ↑ with depth | matched-depth bench (P10-02) before decode claims; ctx512/2048 rows s642/s643 |
| Quant (Q4_K_M→Q8_0/Q5_K/ternary) | bytes/token ↑↓ directly; rank 15: different weights = different claim | quant matrix is product breadth, never ratio evidence vs Q4_K_M ggml |
| `--kv f16/auto`, q8tail | fewer KV bytes, possible convert tax (short-ctx f16 cost real, s332) | long-ctx only; KL/ppl gate, labelled approximate if lossy |
| Draft/speculative (verified) | decode-only; acceptance-rate dependent; exact if verify is exact | only lever that can plausibly give dec ≥1.3× alone; needs draft model decision |
| Session prefix reuse (s424: turn-2 pp 4.97× contended) | repeated-prompt wall-clock only; cold pp unchanged | product win, zero north-star pp credit; quote as session metric |
| Sampler temp path (1.7× local candidate) | sampling overhead only; greedy unaffected | product latency; never in greedy pp/tg ratio |
| Load time / RSS (orig-drop 873 MiB vs repack ~514 MiB) | startup + memory, not tok/s | speed-check must report load+RSS separately (Lemonbuds honesty) |

### A3. Lever combinations that close the gap (priors, to be replaced by measurements)

Priors are subjective, pre-registered here so post-hoc rationalisation is
visible. "P(≥x)" = probability the lever delivers at least x paired on its
axis, integrated bit-identical (or KL-gated where lossy), within one
milestone. Kernel detail is lanes 1–9; sizes here are planning envelopes.

| Lever | Axis | Envelope (paired) | P(≥ envelope low end) | Notes / dead-end fence |
|---|---|---:|---:|---|
| Prefill data-movement diet, NT-store/epilogue form (rank 1) | pp | 1.05–1.25× | 0.55 for ≥1.10 | Neighbour forms DEAD #2/#13/#16/#17; profile share first |
| VNNI prefill dispatch widening / proved vpdpbusd wiring (s284/s444) | pp | 1.00–1.15× | 0.50 for ≥1.05 | Foreign-C already shipped; proved path removes trust, may not add speed |
| Tuple/unpack-free quiet rerun + VNNI form (rank 2, s404/s408) | pp/dec | 1.00–1.14× | 0.40 for ≥1.08 | Portable decode form DEAD #18; gate ≥1.15 matmat pre-integration |
| Decode dispatch autotune per tensor/machine (s133 lineage) | dec | 1.03–1.12× | 0.65 for ≥1.05 | Cheapest decode insurance; measured, not widest-first |
| Threading t4 on unquota'd HW (threadpool design s136) | pp+dec | 1.10–1.60× vs t1 engine; ratio vs ggml-t4 unknown | 0.50 ratio improves ≥1.10 | False-sharing audit s140 must be honoured; VM cannot price it |
| Draft-verified decode (Lemonbuds method; copy-continuation gated) | dec | 1.00–1.60× | 0.35 for ≥1.25 | Needs draft source; exact-verify keeps gen_sha semantics per-token distribution |
| Compact weights / ternary branch (rank 15) | pp+dec bytes | 1.2–2× bytes, quality-gated | n/a — different claim | Jo decision D1; never vs Q4_K_M ggml |
| Approximate long-ctx (q8tail/sampled attn/cache repair) | ctx≥4k dec | 1.05–1.40× at ctx4k | 0.45 for ≥1.10 at ctx4k | KL/ppl gate; labelled approximate; zero short-ctx credit |
| Session prefix reuse promotion (s612) | session pp | turn-2 ~5× (contended measure) | 0.80 product win | Not north-star; ship as API (P10-14) |
| Many-requests aggregate (rank 17) | serving | aggregate only | n/a | Only if serving is a goal (D3); never vs single-user ggml |

Combination arithmetic (multiplicative, central reading: need pp 1.386 /
dec 1.242 to claim 1.05):

- **Conservative stack** (diet 1.10 × dispatch-pp 1.05 = pp 1.155; dec
  dispatch 1.05 × tuple 1.03 = 1.082): closes neither axis centrally
  (pp short 1.20×, dec short 1.15×). P(both axes ≥1.05 central) ≈ 0.10.
  This is the "polish only" future: respectable, not north star.
- **Central stack** (pp: diet 1.25 × VNNI-widen 1.10 × tuple 1.05 = 1.444;
  dec: dispatch 1.10 × tuple 1.08 × micro 1.05 = 1.247): pp clears central
  1.386 with 4% margin, dec exactly at 1.242. P ≈ 0.30–0.40, dominated by
  diet and tuple priors. On conservative reading (need 1.570/1.612) it
  still fails both — hence the reference-machine decision matters more than
  any single lever.
- **Threading stack** (central stack × relative-t4 1.30 pp / 1.20 dec *if*
  engine scaling beats ggml scaling): pp 1.88 / dec 1.50 vs ggml-t4 —
  clears even conservative. But the "if" is unmeasured and ggml threading is
  mature; P(relative-t4 ≥1.20 pp) ≈ 0.40. Highest variance, highest value
  of information: measure early (P10-03), build second.
- **Draft stack** (dec central 1.247 × draft 1.40 = 1.746; pp unchanged):
  decode clears conservative alone; prefill remains the binding constraint.
  Draft without prefill work wins decode headlines and loses the north star.
- **Quant/ternary stack:** can close any gap on paper by changing the model;
  excluded from north-star arithmetic by definition (rank 15). Track as
  separate product branch with its own quality gates (D1).

**Conclusion of the math:** prefill needs one real lever (diet-class, ≥1.20×)
plus dispatch/tuple garnish; decode needs dispatch insurance plus either
tuple/threading/draft. No combination of ≤1.05× micro-levers closes the
central gap — a plan consisting only of micro-levers is a plan to not reach
the north star, and should be labelled as such to Jo rather than padded.

### A4. Scenario table

| Scenario | Assumptions | pp / dec ratio (central machine) | Verdict | Trigger to believe it |
|---|---|---|---|---|
| S-A Polish plateau | micro-levers only, diet <1.10 | ~0.87 / ~0.91 | Not north star; product still shippable | 2 milestones, no lever ≥1.10 paired |
| S-B Central close | diet 1.25, dispatch+tuple land | ~1.09 / ~1.05 | North star on reference machine, claim narrowly | P10-01 matrix ≥1.05 both axes, 3 runs |
| S-C Threading breakout | relative-t4 ≥1.25 | ≥1.20 / ≥1.10 at t4 | North star t4-first; t1 claim separate | unquota'd t4 paired vs ggml t4 |
| S-D Draft decode | acceptance high, verify cheap | pp ~0.85 / dec ≥1.35 | Half-win; prefill becomes sole blocker | draft bench exact-verify ≥1.25 dec |
| S-E Variance mirage | single lucky runner | 1.05+ once, <0.95 on rerun | False claim if published | rerun spread > lever size → P10-01 gate blocks |
| S-F Ternary/product pivot | Jo picks compact-weights branch | n/a vs Q4_K_M | New claim family, quality-gated | D1 decision + KL gate |
| S-G Upstream unblocks | Rattle VNNI/CPUID lands, foreign TU deleted | same speed, proved path | Trust win, not speed win | daily upstream check fires |


## B. Milestone ladder (v21 → v25)

Rules for every rung, no exceptions: candidate dir `engine-vNN-<slug>/` created
under archive rule 13 (manifest/checks regenerated, keep-list respected);
hypotheses pre-registered in the candidate README before benches; paired
interleaved benches labelled [machine tN]; `gen_sha` identity or explicit
KL/ppl gate if lossy; **Colab notebook updated in the same PR as any
engine/compiler/model/bench change (CLAUDE rule 11)** — notebook is currently
unexecuted (MCP 401/tunnel forbidden), so "updated" means cells current +
validation row s196 unblocked by Jo or honestly marked unexecuted, never
silently stale; promotion = Jo's call on a packet (below), pointer flip only,
rollback = previous shipped dir, revert restores it bit-identical; STATUS.md
+ README shipped-pointer + docs/INDEX.md updated in the promotion PR;
foreign-C additions labelled UNPROVED in README/STATUS/packet with oracle/
ASan evidence and a deletion condition. Cadence proposal D6: packet when a
candidate clears its gate, not on a calendar; batch micro-levers into one
candidate rather than promoting weekly noise.

**Promotion packet (template, every rung):** candidate vs shipped paired
pp128/pp512/dec [VM t1] quiet + [reference machine t1, and t4 if threading];
vs ggml same windows; gen_sha f32/f16/auto + Paris/QA scorer; RSS/load;
flags/defaults diff; foreign-C/proof status diff; notebook diff; rollback
pointer; known regressions; explicit ask: promote / park / kill. No packet,
no promotion discussion.

- **v21 — "Measure honestly, dispatch decode" (entry: now).** Contents:
  reference-machine bench matrix (P10-01/02), decode dispatch autotune
  candidate, session prefix-reuse API behind flag (s612), speed-check command
  v0 (P10-16). Exit gate: pp/dec matrix on ≥2 machine classes ×3 runs with
  spread reported; candidate dec ≥1.05 paired vs v20 [VM t1] quiet and pp
  ≥0.99, gen_sha identical; or honest no-promotion with matrix published.
  Rollback: v20-vnni. This rung may ship no engine at all — its product is
  trustworthy numbers.
- **v22 — "Prefill diet" (entry: v21 matrix + profile share ≥15% in
  epilogue/movement).** Contents: rank-1 NT-store/epilogue-layout candidate,
  tuple quiet-rerun integration only if ≥1.15 matmat gate passes. Exit:
  pp128 **and** pp512 ≥1.15 paired vs v21/v20 [VM t1], dec ≥0.99, RSS not
  worse than orig-drop 873 MiB without Jo sign-off, gen_sha identical.
  Kill: diet <1.05 after two forms → S-A declared, prefill strategy re-grill.
- **v23 — "Threads" (entry: unquota'd t4 measurement P10-03 shows relative
  scaling ≥1.10 or Jo overrides).** Contents: threadpool integration (s136
  design, s140 false-sharing fixes), `--threads N` with t1 fast path
  bit-identical, load-threads unified. Exit: t4 paired vs ggml t4 on
  reference machine reported whatever it is; promotion requires engine t4/t1
  ≥2.2× pp and ≥1.8× dec, t1 regression ≤1%, deterministic gen_sha across
  thread counts (or documented nondeterminism + Jo waiver — default: no).
- **v24 — "Decode step-change" (entry: D4 draft decision or tuple/VNNI
  decode proof).** Contents, pick one primary: draft-verified decode, or
  proved vpdpbusd hot-path wiring (s284 4-acc + s444) replacing foreign TU.
  Exit: dec ≥1.20 paired (draft, exact-verify, acceptance reported) or
  foreign TU deleted with dec ≥0.99 (proved path); pp ≥0.99. If neither
  clears, v24 is skipped, not filled with micro-levers.
- **v25 — "Product" (entry: any of v22–v24 shipped, or Jo reprioritises).**
  Contents: one-command setup, chat CLI, model/quant matrix UX, model cards,
  release packaging (section C). Exit: fresh-machine setup→chat→speed-check
  timed and documented; claims on cards match P10-01 matrix exactly.
  North-star claim, if S-B/S-C reached, is made here once, narrowly:
  machine class + threads + pp size + depth + quant named in the claim.

Parallel non-engine tracks (do not block rungs): proved-crate expansion
(s284/s444/s445), upstream Rattle VNNI/CPUID watch (daily check exists),
Qwen4 loader validation (s442/s659, authorised quants only; Qwen3.5/3.8/4
downloads beyond authorisation remain fenced), archive hygiene per rule 13.

## C. Product / API plan (Lemonbuds shape, llm.rattle honesty)

Current state: engine binary + flags, `build.sh` hardcodes VM layout, no
serving API, no chat loop productised, session prefix reuse candidate
unpromoted (s424/s612), sampler temp 1.7× candidate, release assets exist for
compiler/model, Colab notebook unexecuted. Lemonbuds transfer list, mapped:
one-command setup → P10-15; chat → P10-13; effort low/high → P10-13 knobs
(`--effort` mapping to gen budget/think mode, documented as compute, not
quality magic); experts-memory knob → analogue is `--kv`/`--prefill
orig-drop|repack` memory knob + RSS printed before load (P10-17); speed-check
command → P10-16; model cards with honest quality ranges + limits → P10-18;
results CSVs → P10-16/P10-19; licence clarity → P10-20; draft verified →
v24/D4; compact weights → D1; expert shelf → MoE cache only if Qwen4-A3B
becomes a target (s656/s442), not before; sampled attention + cache repair →
approximate long-ctx D2, KL-gated; many-requests aggregate → D3, labelled
separately forever (rank 17).

Design principles: CLI first, library second, server only-if-goal; every
knob prints its cost (RSS, exact/approximate, proved/unproved); defaults =
shipped exact path (`--vnni auto`, `--kv f32`); approximate/lossy always
opt-in and named in output header; no telemetry; model download only with
sha256 pin + licence line shown before fetch; results written as CSV with
machine/threads/model/quant/pp/depth columns so numbers cannot be quoted
stripped of labels.

- **CLI/chat (P10-13):** `rat chat` REPL + one-shot `rat run --prompt`,
  ChatML template, think on/off, `--temp/--top-k/--top-p/--seed`, effort
  presets, streaming tokens, Ctrl-C clean, session save/load. Sampler temp
  candidate integrated only behind seeded-reproducibility gate (s634/s655).
- **Session API (P10-14):** prefix KV reuse as explicit session object
  (create/append/reset), exact-prefix match only, cache-repair only under D2;
  metric = turn-N wall-clock, never cold pp. This is the largest felt
  product win available (turn-2 ~5× contended measure) at zero proof risk.
- **Setup (P10-15):** `setup.sh`/one command: fetch pinned compiler +
  model (sha256 verified, sizes stated: model 396,705,472 B), build, smoke
  Paris check, print next commands. Must work off-VM (kill hardcoded
  `~/workspace/openrattle-01736db1` paths); failure modes loud, resumable.
- **Speed check (P10-16):** `rat speed` = pp128/pp512/dec at stated depth,
  load time, RSS, machine/threads auto-labelled, CSV append, optional
  `--vs-ggml` only if llama-bench present with matched depth/threads and
  both versions printed. Refuses to print a ratio without labels.
- **Model/quant matrix UX (P10-17):** `rat models` table: supported
  arch/quant, exact vs approximate, proved vs foreign-C, RSS estimate,
  download size/licence, known limits (0.6B knowledge limits stated plainly:
  QA 1/5 empty-think greedy is a model limit, not a bug). Q5_K/Q8_0 kernels
  (s437–s441) listed as breadth, not speed claims.
- **Docs/model card (P10-18):** one card per shipped engine+model: ratios
  with machine labels and spread, quality (QA scorer, KL vs ggml 0.0498
  s430, ppl), limits, licence/NOTICE, rollback. Honest ranges, Lemonbuds
  style: "pp 0.67–0.86× ggml [GH Actions t1, runner-dependent]" beats a
  cherry-picked 0.86.
- **Release packaging (P10-19):** tagged release: source + build script +
  checksums + bench CSVs + notebook; binary only if reproducible-build
  story is honest; compiler/model assets already exist — pin and link,
  do not re-host weights without licence check.
- **Server/many-requests (P10-21, gated D3):** only if Jo makes serving a
  goal: shared-prefix pages, aggregate tok/s labelled `aggregate`, per-request
  latency percentiles, admission/memory knob. Until then: explicitly out of
  scope, rank-17 fence.

## D. Risk register

| # | Risk | Likelihood × impact | Mitigation / owner / trigger |
|---|---|---|---|
| R1 | Proof honesty drift: "verified engine" implied while engine is `--unproved -O3` + foreign-C TU | Med × High | README honesty note kept verbatim in every card/release; proved crates listed separately; packet proof-diff; owner Jewel |
| R2 | Foreign-C trust: VNNI TU bug/security, upstream never lands | Med × High | oracle/ASan gates, `--vnni off` bit-identical escape, daily upstream check, s284/s444 proved replacement path, deletion condition in packet |
| R3 | Bench-variance false claim (S-E mirage) | **High × High** (spread > lever size today) | P10-01 matrix, 3 runs/class, 1.05 claim threshold, matched depth, CSV labels; no single-run claims |
| R4 | Upstream drift: Rattle compiler/model/ggml versions move, ratios stale | High × Med | pin compiler commit+sha256, ggml b13368 named in every ratio, re-baseline per milestone |
| R5 | Download/storage: Qwen4 35B-class weights, DO/Colab egress, disk | Med × Med | sha256+size before fetch, authorised quants only (s442), no 3.5/3.8/4 beyond Jo authorisation, storage budget in packet |
| R6 | Licence/NOTICE: CPU-llms Apache-2.0, patches MIT, model licences differ | Med × High | P10-20: reimplement-with-citation default; any port adds LICENSE/NOTICE per `docs/CPU-LLMS-IDEAS.md` checklist; weights never re-hosted un-checked |
| R7 | Agent collision: parallel agents, board/board-claim races, stale worktrees | High × Med | claim rows before work, own rows only, worktree per candidate, delta-check on main-move, archive rule 13 manifest regen |
| R8 | Token burn: refill-to-100 generating low-value rows, bench polling | High × Med | queue rule meaning test (how row moves speed/proof/unblocking), lean briefs, cheap hooks over polling, kill criteria per task |
| R9 | Dead-end retries: re-proposing DEAD families from upstream enthusiasm | Med × Med | `docs/DEAD-ENDS.md` check mandatory in hypothesis section; reopen condition cited or row rejected (ranks 12–14 fences) |
| R10 | Approximate-mode quality: q8tail/sampled attn silently degrades | Med × High | opt-in flag, KL/ppl gate vs f16, output header labels approximate, gen_sha never claimed |
| R11 | Threading nondeterminism / false sharing (s140) | Med × Med | t1 bit-identical fast path, gen_sha across t, FS-1..9 fixes verified before v23 gate |
| R12 | Phone scope creep borrowing north-star budget | Med × Low | D5 priority call; phone labelled product/feel until paired ggml-on-phone exists |
| R13 | Notebook stale/unexecuted while rule 11 claimed | High × Low | same-PR update + execution status line; s196 unblock ask; never claim [Colab] numbers unrun |
| R14 | Promotion by accumulation: micro-levers shipped without packet | Med × High | packet template §B; Jo call only; rollback pointer always named |

## E. Jo decision list (bracketed default = accept-all with "y")

- **D1 Ternary/compact-weights branch:** [defer until v22 gate; rank-15
  fence holds — separate claim family, KL-gated, Jo authorises downloads]
  vs start now as product branch vs never.
- **D2 Approximate long-ctx:** [opt-in only: q8tail/sampled-attn behind
  flags, KL/ppl gate, labelled approximate, ctx≥4k target] vs exact-only
  forever vs default-on at long ctx.
- **D3 Serving scope:** [no server; CLI+session API only; many-requests
  aggregate out of scope] vs prototype server after v25 vs serving as goal.
- **D4 Draft-verified decode:** [spike after v22, draft source = smaller
  Qwen3 quant or copy-continuation gated on break-even; exact verify] vs
  now vs never (proved-path v24 instead).
- **D5 Phone priority:** [parked behind v22; s179/s209 unblock only on Jo
  word; product/feel label] vs phone bench next vs drop phone.
- **D6 Promotion cadence:** [packet-on-gate, batch micro-levers, Jo call
  each time] vs weekly packet vs auto-promote on gate (not recommended:
  promotion is Jo's call by standing rule).
- **D7 Reference machine:** [DO ephemeral c-4-intel fra1 if Jo creates
  account/token + $5/mo alert (s188–s190), else [VM t1] quiet screening +
  Actions matrix] vs Actions-only vs VM-only claims.
- **D8 Claim threshold:** [≥1.05 both axes, 3 runs, named machine class]
  vs ≥1.00 single run (not recommended, R3).

## F. Stop / pivot criteria ("what would make us stop")

1. Two consecutive milestones with no lever ≥1.10 paired on its axis and
   central ratio still <0.90 → declare S-A, stop north-star kernel grind,
   pivot to product/proved-path (v25 + s444) or D1 branch, Jo re-grill.
2. Reference-machine matrix shows pp need >1.60× after v22 diet → prefill
   architecture (not tuning) is the blocker; stop micro-levers, spike
   matmat redesign or accept decode-only claim.
3. Any proof weakening, unlabelled foreign-C, or lossy default proposed to
   hit a number → stop that line immediately; north star does not outrank
   honesty rules.
4. Bench spread remains >15% after P10-01 protocol on reference machine →
   stop ratio claims entirely until measurement is fixed; ship product only.
5. Token/board cost: refill rows failing the meaning test twice in a row →
   pause refill, audit queue (R8) before new work.
6. Upstream Rattle lands VNNI/CPUID → pivot foreign TU to deletion sprint
   (S-G) ahead of new levers; trust win banked first.

## G. Task registry P10-xx

Format per task: wave/priority · depends · files · steps · hypothesis (pre-register
before work) · gate · kill · estimate median (p10–p90, agent-hours unless noted) ·
owner · risk · existing-row mapping. Waves: W0 measure (now), W1 v21, W2 v22,
W3 v23/v24, W4 v25 product. Priorities P0 gate-blocking, P1 milestone, P2 breadth.
All engine candidates: archive rule 13, notebook rule 11 same-PR, paired labelled
benches, gen_sha/KL gate, promotion packet §B, Jo promotes.

**P10-01 Reference-machine bench matrix.** W0/P0 · dep D7 · files `bench-fair7/`,
`tools/bench_matrix.py`, results CSV · steps: pin protocol (pp128/512, dec depth
128/512, t1, 7 interleaved rounds, loadavg recorded), run v20 vs ggml b13368 ×3
per class ([VM t1] quiet, [GH Actions t1] Xeon+EPYC, DO if D7), publish spread ·
hyp: spread within class ≤8% pp / ≤12% dec after protocol · gate: matrix CSV +
README with per-class ratios, no averaged headline · kill: spread >15% → F4,
fix measurement first · est 4h (2–9h) · owner Jewel · risk R3/R4 · rows s648
pp128 fair7, s640/s641 pp256/1024, s188–s190 DO harness.

**P10-02 Matched-depth decode comparison.** W0/P0 · dep P10-01 · files
`bench-fair7/depth.md`, harness flag · steps: ggml tg at depth 128/512 vs engine
same depth (or engine depth-0 mode), quantify handicap · hyp: matched depth
improves dec ratio 3–10% (measurement, labelled) · gate: both depths reported,
headline uses matched · kill: harness cannot match → state handicap in every
dec claim · est 2h (1–4h) · owner unassigned · R3 · rows s642/s643 ctx512/2048.

**P10-03 Unquota'd t4 scaling measurement.** W0/P0 · dep D7 (DO/Actions t4) ·
files `bench-thread4/` · steps: shipped v20 (t1 path) + threaded candidate vs
ggml t1/t2/t4 same machine, pp/dec, gen_sha per t · hyp: relative-t4 pp ≥1.10 ·
gate: scaling table both engines; v23 entry decision data · kill: relative-t4
<1.00 → v23 descoped to load-threads only · est 3h (2–6h) · owner Jewel ·
R11 · rows s590/s591 t2 quiet, s644 t2 fair, s136/s140 design/audit (done docs).

**P10-04 Decode dispatch autotune candidate.** W1/P1 · dep P10-01 · files
`engine-v21-dispatch/` (rule 13) · steps: per-tensor/machine measured dispatch
table (portable vs VNNI decode), autotune at load with cached table, `--vnni`
flags preserved · hyp: dec ≥1.05 paired vs v20 [VM t1], pp ≥0.99 · gate: quiet
paired + Actions rerun, gen_sha identical, off-mode bit-identical · kill:
<1.02 after two tables → park, dispatch is not the lever · est 6h (3–12h) ·
owner Quill/Jewel · R2/R9 · rows s593 minbytes autotune, s575 norm fuse (parked).

**P10-05 Prefill profile-share audit.** W1/P0 · dep none · files
`perf-prefill-share/` · steps: profile v20 pp128/512 epilogue/residual/movement
share, compare rank-1 diet addressable fraction · hyp: addressable ≥15% pp time ·
gate: share table decides v22 entry · kill: <8% → diet descoped, re-grill
prefill (F2) · est 3h (2–5h) · owner unassigned · R9 · rows s581 Q6 roofline
(parked), CPU-LLMS rank 1.

**P10-06 Prefill data-movement diet candidate.** W2/P1 · dep P10-05 · files
`engine-v22-diet/` · steps: NT-store/position-major epilogue form only (DEAD
neighbours fenced), pp128+512 paired each form · hyp: pp ≥1.15 both sizes, dec
≥0.99, gen_sha identical · gate: §B v22 exit · kill: <1.05 two forms → S-A/F1 ·
est 12h (6–24h) · owner Jewel/Quill · R9/R14 · rows s561/s562/s566/s567/s569
parked prefill confirms (absorb or close with evidence).

**P10-07 Tuple/unpack-free quiet rerun + integration decision.** W2/P1 · dep
P10-05 · files `archive/perf-*/` evidence, candidate only if gate · steps: quiet
rerun s404 Q4 n8 + s408 Q6 pair in VNNI/maddubs form, matmat bench first ·
hyp: matmat ≥1.15 paired [VM t1] · gate: ≥1.15 pre-integration, else close ·
kill: <1.08 quiet → DEAD entry update, no third rerun · est 5h (3–9h) · owner
unassigned · R9 · rows rank 2, s583 Q8 matvec (parked).

**P10-08 Threadpool integration (v23).** W3/P1 · dep P10-03,D6 · files
`engine-v23-threads/`, `docs/THREADPOOL-DESIGN.md` impl notes · steps: persistent
pool per s136, FS-1..9 fixes s140, `--threads`, t1 fast path · hyp: t4/t1 pp
≥2.2×, dec ≥1.8× reference machine, t1 regression ≤1%, gen_sha t-invariant ·
gate: §B v23 exit + ggml t4 paired · kill: nondeterminism or t4/t1 <1.6 pp →
park, keep load-threads · est 16h (8–32h) · owner Jewel · R11/R7 · rows
s590–s599 threading family (claim subset, close rest as superseded).

**P10-09 Draft-verified decode spike.** W3/P1 · dep D4 · files `perf-draft/`,
candidate only if gate · steps: draft source per D4, exact verify, acceptance +
verify-cost bench, copy-continuation break-even check · hyp: dec ≥1.25 paired,
distribution exact · gate: acceptance/cost table + gen distribution check ·
kill: <1.10 or draft download unauthorised → close, v24 = proved path · est 10h
(5–20h) · owner unassigned · R5/R10 · rows rank 3/4 family, DEAD #10 fence.

**P10-10 Proved vpdpbusd hot-path wiring (foreign-TU deletion path).** W3/P1 ·
dep s284 · files `crates/`, `engine-v24-proved/` · steps: 4-accumulator unroll
proof, wire proved dot into hot path (s444), delete foreign TU when parity ·
hyp: dec/pp ≥0.99 vs v20 with proved path · gate: proved CI green, no weakened
contracts, packet proof-diff · kill: proof stalls >2 milestones → keep foreign
TU labelled, do not weaken · est 14h (7–30h) · owner Jewel · R1/R2 · rows s284
doing, s285 bench, s444, s445.

**P10-11 Long-ctx approximate pack (q8tail + sampled attn + cache repair).**
W3/P2 · dep D2,s420 unpark · files `perf-longctx/`, flag in candidate · steps:
ctx4k speed/RSS, KL/ppl vs f16, `--kv q8tail` opt-in only · hyp: ctx4k dec
≥1.10, KL within pre-set bound · gate: KL gate + labelled approximate in output ·
kill: KL bound missed or <1.03 speed → flag removed · est 8h (4–16h) · owner
unassigned · R10 · rows s611 q8tail confirm, s614 RSS model, s420, rank 7.

**P10-12 Ternary/compact-weights branch spike.** W4/P2 · dep D1 (Jo authorises
downloads/quality bar) · files `docs/TERNARY-BRANCH.md` first, no code before
decision · steps: quality-gate design (KL vs original s430 harness), bytes/token
model, licence check · hyp: ≥1.3× bytes saving at KL bound Jo sets · gate: Jo
go/no-go on paper before any download · kill: D1=never/defer → row closed ·
est 4h paper (2–6h) · owner Jewel · R5/R6 · rows rank 15, s442 Qwen4 fence.

**P10-13 Chat CLI + effort knobs.** W4/P1 (prototype W1) · dep P10-14 session ·
files `tools/rat/` or `cli/` · steps: REPL/one-shot, ChatML, think/effort
presets, temp/top-k/top-p/seed, streaming, sampler-temp candidate behind seeded
gate · hyp: felt latency = engine dec, no CLI overhead >2% · gate: QA scorer
5/5 fit mode via CLI, seeded reproducibility · kill: overhead >5% → thin wrapper
redo · est 8h (4–14h) · owner unassigned · R1 (limits stated) · rows s636 chat
template2, s634/s655 sampler, s609 logits-sampler fuse.

**P10-14 Session prefix-reuse API promotion.** W1/P1 · dep Jo promotion call on
candidate · files candidate engine dir + `docs/SESSION-API.md` · steps: exact-
prefix session object, append/reset, turn-N metric bench quiet · hyp: turn-2
wall ≥3× vs cold (contended 4.97× s424 to confirm quiet) · gate: exactness
(gen_sha per turn = cold), memory bound stated · kill: exactness fail → remain
candidate · est 6h (3–10h) · owner Quill/Jewel · R10 (exact only) · rows s612
prefix session integrate, rank 6.

**P10-15 One-command setup.** W4/P1 · dep P10-20 licence lines · files
`setup.sh`, README run section rewrite · steps: pinned compiler+model fetch
sha256, off-VM paths, build, Paris smoke, resumable failures · hyp: fresh
machine → chat ≤15 min excl. download · gate: clean-container/VM run timed,
documented · kill: compiler fetch unpinnable → document manual step honestly ·
est 6h (3–12h) · owner unassigned · R4/R5 · rows release assets exist, s196
notebook CI (blocked, Jo unblock).

**P10-16 Speed-check command + results CSV.** W1/P0 · dep P10-01 protocol ·
files `tools/rat-speed.*`, `results/*.csv` schema · steps: pp128/512, dec depth,
load, RSS, auto machine/threads label, optional matched ggml · hyp: overhead
<1%, labels un-strippable in CSV · gate: CSV from P10-01 reproduced by command ·
kill: ggml matching impossible → ratio output removed, engine-only numbers ·
est 5h (3–8h) · owner Jewel · R3 · rows s646 sampler idle, s647 longgen drift,
rank 18 bench discipline.

**P10-17 Model/quant matrix UX + memory knob.** W4/P2 · dep P10-13 · files
`cli/` models table, `--memory` preset mapping kv/prefill/RSS · steps: supported
arch/quant table, RSS estimate pre-load, exact/approximate + proved/foreign
columns · hyp: user can predict RSS ±10% · gate: table matches shipped reality,
Q5_K/Q8_0 breadth labelled · kill: arch support overstated → trim table to
tested only · est 4h (2–7h) · owner unassigned · R1/R5 · rows s69/s167/s168
1.7B/4B (download-gated), s656 MoE cache2.

**P10-18 Model cards + docs honesty pass.** W4/P1 · dep P10-01,P10-16 · files
`docs/MODEL-CARD-v20.md` (+ per promotion), README/INDEX sync · steps: ratio
ranges with labels/spread, QA/KL/ppl, limits, rollback, licence · hyp: every
number traceable to CSV/dir · gate: claim audit vs P10-01, zero unlabelled
ratios · kill: number untraceable → removed, not footnoted · est 4h (2–6h) ·
owner Jewel · R1/R3/R6 · rows s630–s632 KL/ppl/greedy, rank 18.

**P10-19 Release packaging.** W4/P2 · dep P10-15,P10-18,D6 · files release
notes template, checksums, notebook · steps: tag, source+setup+CSV+card bundle,
compiler/model asset pins linked not re-hosted · hyp: release reproducible from
tag+setup · gate: clean rebuild from release artefacts · kill: binary not
reproducible → source-only release, stated · est 5h (3–9h) · owner unassigned ·
R4/R6 · rows rule 11 notebook, s196.

**P10-20 Licence/NOTICE pack.** W1/P0 · dep none · files `LICENSE`, `NOTICE`,
`docs/LICENCE.md` · steps: repo licence decision (Jo), CPU-llms Apache-2.0 +
patches MIT checklist from `docs/CPU-LLMS-IDEAS.md`, model licence lines per
download · hyp: any future port has a checklist, no silent copying · gate: Jo
picks repo licence; NOTICE present before any port · kill: Jo defers repo
licence → NOTICE + citation discipline still land · est 2h (1–3h) · owner Jewel ·
R6 · rows rank 15–18 attribution, H5.

**P10-21 Server / many-requests prototype.** W4/P2 · dep D3=serving goal only ·
files `server/` (new, rule 13) · steps: shared-prefix pages, aggregate +
per-request latency, memory/admission knob · hyp: aggregate ≥2× single at 8 req
labelled aggregate · gate: aggregate never compared to single-user ggml in any
doc/CSV · kill: D3=no → row stays closed, rank-17 fence · est 16h (8–32h) ·
owner unassigned · R3/R8 · rows rank 17, s612 session base.

**P10-22 Promotion-packet automation.** W1/P1 · dep §B template · files
`tools/promotion_packet.py`, `docs/PROMOTION-PACKET.md` · steps: gather paired
ratios/gen_sha/RSS/flags/proof-diff/notebook-diff into packet md · hyp: packet
assembly <30 min, no hand-copied numbers · gate: v21 packet generated, numbers
match CSVs · kill: automation mislabels → manual packet, tool fixed or dropped ·
est 4h (2–7h) · owner Jewel · R3/R14 · rows s547 checklist lineage, D6.

**P10-23 Board/queue hygiene + dead-end fence check.** W0/P1 · dep none · files
board rows, `docs/DEAD-ENDS.md` cross-refs · steps: map P10 tasks to existing
92 todo, close superseded parked rows with evidence links, meaning-test refill ·
hyp: todo ≤60 meaningful rows after dedupe, zero DEAD-family rows without reopen
condition · gate: board delta reported, claim-before-work honoured · kill:
dedupe would drop Jo-placed rows → flag, never overwrite · est 3h (2–5h) ·
owner Jewel · R7/R8/R9 · rows s561–s659 refill family, queue rule 7.

**P10-24 Colab notebook execution + rule-11 enforcement.** W1/P1 · dep Jo
unblock s196 / auth route · files `notebooks/`, CI check · steps: update cells
to v20, execute or mark unexecuted with reason, CI stale-notebook check ·
hyp: notebook runs end-to-end or blocker is named exactly · gate: [Colab tN]
numbers only if actually run; same-PR rule check in CI · kill: auth still
blocked → status line + Jo manual step, no fake numbers · est 4h (2–10h) ·
owner Jewel · R13 · rows s196 blocked, s209 phone pack (separate, D5).

## H. Sequencing summary

W0 (now, parallel): P10-01/02/03 measurement, P10-05 profile, P10-20 licence,
P10-23 board hygiene, D1–D8 to Jo. W1 v21: P10-04 dispatch, P10-14 session,
P10-16 speed, P10-22 packet, P10-24 notebook. W2 v22: P10-06 diet, P10-07 tuple.
W3: P10-08 threads / P10-09 draft / P10-10 proved (pick by W0 data + D4),
P10-11 long-ctx. W4 v25: P10-13/15/17/18/19 product, P10-12/P10-21 only on
D1/D3. Critical path to a defensible north-star claim: P10-01 → P10-05 →
P10-06 → packet → Jo. Everything else is insurance, breadth, or product —
valuable, but none of it substitutes for one real prefill lever measured on a
named machine. Estimates total ≈150 agent-hours median across P10-01..24 if
all run; gated rows (P10-09/12/21) should not start without their Jo decision.
