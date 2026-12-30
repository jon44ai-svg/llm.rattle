# Qwen4 support plan + pricing (s723, wave 1)

Jon authorized Qwen4 MoE support implementation 2026-12-31 00:34 IST
("after pricing, begin implementing"); rows s723–s730 claimed by the
coordinator. This doc is the pricing/plan lane (s723). It authorizes
nothing by itself beyond wave 1 as claimed: shipped
`engine-v20-residue` untouched, no spend without a cap from Jon.
Update 2026-12-31 00:39 IST: Jon chose B1 — "Resume VM Qwen4
download for real-35B Paris" (manifest c51f43fd87d9eb68, shards 2+3
only, ~7.1 GiB left, foreground broker workers=4 keep-alive,
~60-75 min at egress cap, sha256 verified on completion; Qwen3.8
queue stays disabled). Tier B is gated on that sha256 signal; no
real-file load before it, and benches must not contend with the
download's egress.

## Ground truth (verified in-repo, base `dd075e6`)

Real file: ggml-org `Qwen4-35B-A3B` Q4_K_M split,
32,897,838,496 B in 3 shards, arch `qwen4exp`, 40 layers
(30 gated-delta-net + 10 full, interval 4), hidden 2048,
heads 16/2 head_dim 256, experts 256/used 8, expert_ffn 512 +
shared 512, hc_count 4 / low_rank 256, indexer 4×128 top_k 2048
compress 4, PLE on blk.1 only (ngram 3, heads_per_ngram 8 ⇒ 16
hash rows/token, dim 128, IQ4_NL table [128, 160003584] =
11.52 GB), vocab 248320 untied Q8_0 embd+output, ctx 1,048,576,
882 tensors, histogram F32 324 / Q8_0 304 / BF16 133 / Q4_K 120 /
IQ4_NL 1 (`models-later-qwen/README.md`, s442;
`docs/later-qwen-gha-validate.md`, s683 run 52403267068).

Already done, not to redo:

- s681 loader validator accepts the real split inventory and names
  `kernel_missing=(BF16, IQ4_NL, Q8_0)`, suites 54/54
  (`later-qwen-fences-s680-s681/`). Shipped engine dispatches
  Q4_K/Q6_K matvec only.
- s113 MoE kernels synthetic: routing (softmax top-k renormalised
  + sigmoid shared gate), expert dequant/dispatch for
  Q4_K/Q5_K/Q6_K/Q8_0 in C probe form (`archive/kernels-moe/`).
- s115 synthetic trunk reference: full qwen4exp forward semantics
  in Python (HC, delta-net, QSA indexer, PLE, MoE), 25/25 checks,
  QA fixture 6/6 (`archive/qwen4-synth-s115/model.py`). Semantics
  are llama.cpp-source-derived; shared-misreading risk is recorded
  there and only real-file logits cure it.
- s443 expert-residency ("shelf") design
  (`docs/design/qwen4-expert-shelf/README.md`): parametric,
  scenario A. **Its numbers are now superseded** (see below); its
  design (resident dense set, per-layer-quota expert cache,
  LFU+admission, pread shelf, stats) transfers.

Byte arithmetic at real geometry (this doc; GB = 1e9 B):

| piece | bytes | per-token traffic |
|---|---:|---:|
| Expert pool: 40×256 experts × 3·2048·512 params Q4_K | 18.12 GB | routed 40×8×1.77 MB = 566 MB |
| PLE table IQ4_NL | 11.52 GB | 16 hash rows ≈ 1.2 KB gathered |
| Everything else (attn/ssm/HC/indexer/shared/router/embd/output) | 3.26 GB | output head alone 540 MB; shared experts 134 MB |
| Total file | 32.90 GB | active ≈ 1.7–1.9 GB/token (est., incl. attn/ssm/HC) |

Consequences that change s443's conclusions: the file is 32.9 GB,
not 19–21 GB, because PLE (11.52 GB) + untied Q8_0 head were not
in scenario A. But PLE traffic/token is ~zero — it is a
residency/random-access problem (16 scattered row reads/token),
not a bandwidth problem. The expert pool is 18.12 GB (s443: 16.3)
and routed traffic 566 MB/token (s443: 1.02 GB) — the shelf math
is *better* than s443 feared once PLE is kept off the resident set.
Resident set excluding PLE and token_embd rows ≈ 2.7 GB.

Machines: VM 7.8 GiB RAM, Jon PC 16 GB, phone 12 GB — the 33 GB
file fits none resident. GH Actions ubuntu-24.04: 16 GB RAM but
~14 GB disk (`docs/GITHUB-ACTIONS.md`) — the file does not fit on
disk there at all. Colab CPU: 12 GiB RAM (same doc).

## Estimate basis (read before the numbers)

- **Dense precedent:** repo initial commit 2026-12-26, real
  Qwen3-0.6B Paris the same day, shipped v19→v20-residue by
  2026-12-28, and paired vs ggml still pp 0.713 / decode 1.0785
  at promotion (s687) — i.e. *correctness was ~1 calendar day of
  multi-agent work; north-star prefill parity is still open after
  4–5 intense days.* Estimates below follow that shape:
  correctness tiers are priceable, speed tiers are ranges with
  kill gates, not promises.
- **Assets above** remove the spec-discovery cost dense Qwen3
  paid: semantics oracle (s115), routing/dequant probe (s113),
  loader contract (s681), residency design (s443). What remains
  is Rattle-language implementation + real-shape debugging.
- Units: **agent-minutes** (sum over parallel lanes) split
  Quill vs Jon, as ranges. Wall-clock with 4–6 lanes is roughly
  agent-minutes ÷ lanes *if* lanes don't contend for the VM
  (1.5 shared vCPU) or merge-conflict; treat wall-clock as the
  optimistic end. Uncertainty is widest where stated; a range
  whose top is 2× its bottom is honest, not padded.

## Tier A — synthetic qwen4exp correctness in a Rattle candidate (wave 1, s724–s728)

Scope: Q8_0 / BF16 / IQ4_NL kernels, split-GGUF loader, and a
Rattle candidate trunk at synthetic scale checked against the
s115 reference. Candidate dir only; shipped engine untouched.

| piece | Quill agent-min | notes |
|---|---:|---|
| Q8_0 matvec kernel + oracle gate | 60–180 | s113 C dequant exists; Rattle form + shapes (attn/head) are the work |
| BF16 matvec/widen kernel + gate | 45–120 | HC down/up, indexer proj, ssm_beta_alpha shapes |
| IQ4_NL row gather/dequant + gate | 60–180 | PLE gather only, not a general matvec; codebook exactness vs gguf-py |
| Split-GGUF loader (3 shards, tensor→shard offsets, named rejects) | 120–300 | extends s681 contract; synthetic split fixture, no real bytes |
| Rattle candidate trunk vs s115 (HC, delta-net, QSA, PLE, MoE+shared, state snapshot/restore, greedy fixture) | 480–1,200 | the tier's bulk; Rattle friction + state-completeness bugs are the variance |
| Integration, CI wiring, PRs, coordination | 120–300 | per-lane gates, merge order |
| **Tier A total** | **900–2,300** | wall-clock ~240–600 min at 4–6 lanes, no contention |
| Jon | 10–30 min | lane decisions/reviews only; no download, no spend, no promotion |

Pre-registered success criteria: candidate reproduces s115
logits/greedy ids on the synthetic geometry within a stated f32
tolerance (bitwise where op order is pinned), chunked ==
single-shot state, mutated split headers reject named, each new
kernel bit-exact vs its oracle. Kill/park: if the trunk cannot
match s115 after the top of its range, park and report the first
diverging component — do not loosen tolerance to pass; if a
kernel needs foreign C, stop for Jon's trust call (new TU = new
trust surface, per plan-2026-12-28/04 invariant 2).

**What wave 1 does NOT prove:** synthetic ≠ real support. No real
weights read, no Paris, no tokenizer-on-real-vocab proof, no
residency/RAM claim, **no speed claim of any kind** (synthetic
geometry, unoptimized candidate), no proved status. It proves
the trunk arithmetic and the loader/kernel contracts are ready
to meet the real file.

## Tier B — real 35B Paris (route chosen: B1, download resumed 00:39 IST)

Incremental beyond A, common to both routes: minimal residency
loader (resident dense set + expert-slot cache + PLE/embd row
reads via pread; s443 policy in its simplest form — Paris needs
correctness, not hit-rate tuning) 300–700; qwen4 tokenizer
encode/decode verification at vocab 248320 60–240; real-shape
wiring + first-divergence hunt vs ggml logits 240–900 (the
tier's main uncertainty: s115/s113 shared-misreading risk lands
here); Paris/QA harness run 30–90. **Common: Quill 630–1,930
agent-min.**

### B1 — resume the paused VM download

Remaining 7.06 GiB (bitmaps shard2 5459/6674, shard3 576/1168,
4 MiB chunks). At the measured ~1.9 MiB/s aggregate egress cap:
~63 min best case; 90–180 min realistic under contention.
Approval-card risk is the real cost: signed URLs expire ~hourly
and each reconnect can raise a card batch (2026-12-28/29
history); expect Jon interruptions, budget **Jon 15–45 min**
spread over the download, with spam recurrence possible despite
keep-alive. Then sha256 verify of 32.9 GB (~5–20 min) and runs
on the VM shelf: expert cache ≈ 2.5 GB ⇒ f ≈ 0.14, miss traffic
≈ 488 MB/token from VM disk — Paris (prompt + ~16 tokens) is
minutes per run, iteration is slow, and a 33 GB mmap/pread
working set beside sibling workers carries OOM risk that must be
fenced (flock, MemAvailable gate, as s442 H8). Quill incremental
beyond common: 60–180 (download babysitting, verify, shelf
tuning for VM). **B1 total beyond A: Quill ~700–2,100, Jon
15–45, elapsed dominated by download.** No money spent.

### B2 — remote RAM (rented ≥48 GB CPU pod)

Full-resident: 32.9 GB file + KV/state/activations, no repack
doubling if weights are used in place ⇒ 48 GB RAM class
(64 GB comfortable). Download happens on the pod (fast,
no VM egress, no approval cards), iteration is resident-speed,
and the same machine serves tier C's ggml pairing. Quill
incremental beyond common: 120–300 (pod provisioning script,
transfer/build, teardown discipline — pod always deleted).
**Jon 10–20 min**: approve a spend cap and the pod class.
Money: prior RunPod benches in-repo cost $0.010–$0.106 per short
run ($0.185 total, docs/PROMOTION-STACK-S703-PACKET.md), but
those were small CPU pods; **a ≥48 GB pod's $/hr is not in-repo
evidence and must be quoted to Jon before dispatch** — this doc
does not invent it. Session shape: 60–180 min wall per Paris
session once tier A + common work is ready.

Routes considered and not recommended for first Paris:
GH Actions (14 GB disk < 32.9 GB file — cannot hold it; streaming
range-reads per token would re-fetch expert/PLE traffic over
HTTP, not viable); Colab 12 GiB (shelf f ≈ 0.29, OAuth ~1 h
windows and reconnect friction, Jon 10–30 min per session —
viable fallback if Jon prefers no spend and no VM cards);
Jon's PC 16 GB (shelf f ≈ 0.51, best *sustained local* home
later, but Jon downloads 33 GB at home bandwidth — unknown —
and every iteration is a Jon-run roundtrip: Jon 15–45 min setup
plus per-run minutes); phone 12 GB (f ≈ 0.29, 33 GB storage,
runs-at-all only).

Recommendation at pricing time was B2 for iteration speed; Jon
chose B1 (zero spend, VM download resume) 2026-12-31 00:39 IST.
B2 remains the fallback if VM shelf iteration proves too slow for
the divergence hunt — that would need a fresh spend cap from Jon.

Pre-registered success: sha256-verified file (B1) or
manifest-pinned fetch (B2), Paris correct greedy, logits vs
ggml on the same prompt within a stated tolerance or first
divergence named by layer/component, residency stats printed
(hit rate, miss MB/token — never silent disk-bound). Kill/park:
if divergence hunt exceeds its range top with no component
named, park with the evidence; if B1 cards recur beyond the
predicted batch, stop the download again rather than spam Jon.

## Tier C — paired bench vs ggml + optimization

Needs tier B on a machine both engines can run resident
(B2-class) or an explicitly same-shelf pairing; host-labelled,
interleaved, A/A spread reported, per bench discipline.
First honest paired number (harness adaptation, pp/tg, A/A,
one replication): **Quill 300–700, Jon 5–15** (approve session).
Expectation setting, from byte arithmetic only: decode is
bandwidth-shaped (~1.7–1.9 GB active/token, of which output
head 540 MB and routed experts 566 MB), so decode parity is
plausible but not promised; prefill needs grouped-expert matmat
(chunk touches ~all experts/layer, s443 H5) and dense precedent
says prefill is where ggml's lead lives (0.713 at promotion).
Optimization toward parity: **Quill 2,000–6,000+ agent-min,
Jon 15–45** across decisions, success not guaranteed.
Kill/park: pre-register each lever's gate (paired ratio +
identity/KL) before running it; a lever that fails its gate
twice (one authorized replication) parks; if decode paired
ratio is < 0.7 after the first optimization wave, report and
let Jon re-decide scope rather than grinding.

## Tier D — proved / north-star

Proved: new kernels + trunk enter the proved-crate story or are
explicitly flagged unproved surface. Precedent: 5 proved crates
cover Q4_K/Q6_K pieces only; the dense engine itself is
unproved. Full qwen4exp proof is **Quill 5,000–20,000+
agent-min, Jon 30–90**, possibly upstream-blocked (Rattle
surface limits have gated dense work before) — priceable only
as an order of magnitude. North-star (paired pp **and** decode
> 1.0 vs ggml, same model/quant/hardware/threads, replicated,
identity/KL gates green): open-ended; dense Qwen3 has decode
1.0785 / pp 0.713 after 4–5 days, so claiming a date for Qwen4
north-star would be fabrication. Kill/park: tier D starts only
on Jon's explicit call after tier C numbers exist; park if
proof obligations exceed upstream surface — flag, don't weaken.

## Summary table

| tier | Quill agent-min | Jon min | money | gate to start |
|---|---:|---:|---|---|
| A synthetic correctness (wave 1) | 900–2,300 | 10–30 | none | authorized 2026-12-31 |
| B1 real Paris via VM download resume | +700–2,100 | 15–45 | none | CHOSEN 00:39 IST; gated on shard sha256 |
| B2 real Paris via rented ≥48 GB | +750–2,230 | 10–20 | pod $/hr TBD, cap first | Jon approves cap |
| C paired bench + optimization | 2,300–6,700+ | 20–60 | bench sessions | tier B Paris |
| D proved / north-star | 5,000–20,000+ | 30–90 | sessions | Jon's call after C |

Risks that move every estimate: s115 semantic misreading
(lands in B), Rattle-language friction on HC/QSA/PLE state
(lands in A), VM contention inflating wall-clock, approval-card
recurrence (B1), pod price/availability (B2), and ggml's Q8_0
non-expert path being faster than our candidate's by more than
the byte math suggests (lands in C). No estimate here includes
promotion: shipping a Qwen4 engine is Jon's separate call after
tier C evidence, exactly as residue was.

## Wave 1 actuals (2026-12-31, s728)

Tier A landed in ~35 min wall / ~120 Quill agent-min vs 900–2,300
priced: s115 reference, s681 inventory, engine-synth template and
kernels-q8 reuse removed most of the priced risk. Gates: kernels
25/25 exact, loader 15/15, trunk gen exact max|dlogit| 6.9e-6,
cross-lane gate exact max|dlogit| 9.6e-6, prefill==decode bitwise.
Open finding carried to tier B: QSA selection vs llama.cpp b13368
diverges when top-k binds (s733) — resolve before trusting real-file
logits diff. B1 download resumed by Jon 00:39 IST; tier B starts on
sha256 signal, s442/s684/s729 sequencing via parent.

## Wave 2 status + Paris runbook (2026-12-31)

Wave 2 prep claimed: s733 QSA semantics vs llama.cpp, s734 dispatch
wiring (quiet re-bench deferred), s735 residency loader — lane
`quill/qwen4-w2-s733-s735`; lane C runbook prep on
`quill/qwen4-w2-runbook`. Real-file load/Paris still gated on the
parent sha256 signal for shards 2+3 (manifest `c51f43fd87d9eb68`);
no load before it. When the signal lands, follow
[`docs/qwen4-paris-runbook.md`](qwen4-paris-runbook.md): exact
sequenced s442-close / s684 ggml Paris+bench / candidate shelf
Paris / logits-KL diff procedure with RAM/flock gates, board
transition templates, failure tree, and rule-12 hypotheses
template; every unverified flag/path marked UNVERIFIED with its
run-time check.
