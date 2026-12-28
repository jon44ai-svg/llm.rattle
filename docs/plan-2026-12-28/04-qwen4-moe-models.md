# Lane 4/10 — Qwen4 / MoE / larger-models roadmap (llm.rattle)

Planning only, 2026-12-28. Base: worktree `llm.rattle-plan-20261228` @
origin/main `adbfb77`, board 570 done / 92 todo / 1 doing / 6 blocked.
Shipped: `engine-v20-vnni` on Qwen3-0.6B Q4_K_M, `gen_sha 6f9867799d6f`;
foreign-C VNNI is Jo-approved but UNPROVED — every new-model task below
inherits that status and must never silently extend the trust surface
(new C, new TU shapes, new quant types each re-open the question).
No downloads in this lane; this file authorises nothing by itself.

## 0. Ground truth this plan stands on (verified in-repo)

- CLAUDE rule 10: arch params metadata-driven from GGUF; Qwen4 priority;
  s320 (Qwen3.5 hybrid layers Qwen4 reuses) before s115; Jon authorised a
  real Qwen4 35B-A3B GGUF in Q4_K_M / Q5_K_M / Q6_K / Q8_0 (Q5_K, Q8_0
  kernels were s321/s322, now history — re-verify what actually landed
  before assuming either kernel exists in v20). Qwen3.5 / Qwen3.8
  downloads still need Jon's authorisation. Ternary T-Qwen4-35B-A3B
  (TernaryNet, via Lemonbuds HF card) is **not** explicitly authorised:
  Jo decision D1 below; both branches planned.
- Loader today: `loader/gguf-rattle/gguf_parse.rt` hard-rejects
  `general.architecture != "qwen3"`, requires `qwen3.*` keys
  (context/embedding/block/ffn/head_count/head_count_kv/key_length);
  engine reads dims from `token_embd.weight` (vocab = dims[1]) but layer
  tensor sets are dense-Qwen3-shaped. MoE/hybrid tensor sets clean-reject
  (per `docs/design/qwen4-expert-shelf/README.md`, s443). So Qwen4 is a
  loader + layer-graph project first, a kernel project second.
- VNNI TU gate today (`engine-v20-vnni/vnni_decode.c:39-40`): type ∈
  {4,6} only, `rows % 16 == 0`, `cols % 256 == 0`, else create fails.
  Qwen3-0.6B shapes (1024/2048/3072, vocab 151936 = 16·9496) all pass.
  MoE expert shapes are the risk: scenario-A expert gate/up is
  m×h = 768×2048 (768%16=0 ✓, 2048%256=0 ✓), down is h×m = 2048×768
  (768%256=0 ✓) — passes *if* real dims are that friendly. A real
  h=2048, m=512/640/1024 mix, a shared-expert width, a router matrix
  E×h (E=128/256 ✓ rows, but E=96/160 ✗), or a DeltaNet projection
  with cols not multiple of 256 each breaks a different TU. Fallback
  path (portable Rattle kernel) must exist per-tensor, loudly logged,
  never silent — and its speed is part of the fair ratio, not hidden.
- Expert-shelf design exists and is parametric only (s443): scenario A
  L=48 E=128 k=8 h=2048 m=768 is a *proxy*, not a Qwen4 claim. Q4 pool
  16.3 GB, routed 1.02 GB/token, expert 2.65 MB, f=0.55 PC (16 GB) /
  0.31 phone (12 GB), disk-bound decode 5.5 tok/s @2.5 GB/s NVMe at
  hit=f, prefill streams ~whole pool per chunk (B=64 already touches
  98% of experts/layer). Gates G1 shapes / G2 routing trace hit(f) /
  G3 disk+compute / G4 quality precede implementation. This plan
  operationalises G1–G4 as tasks; it does not re-litigate the math.
- CPU-LLMS-IDEAS rank 10 (expert shelf: evict by
  P(needed)/layers-until-reuse, probabilistic early reads, lossless
  packed form −13.5% for slow disk; methods #13, qwen4 #11) and rank 15
  (compact weights = new denominator, never a ggml-ratio claim) and
  rank 18 (synthetic made-up-model checksums before download) are the
  three Lemonbuds transfers this lane uses. CPU-llms code is Apache-2.0;
  reimplement-from-citation is the route; any copied code owes licence
  text + NOTICE (repo currently has neither). Upstream numbers
  (8/256 experts/token/layer on their Qwen4 build, MTP guesser verified,
  4-bit embedding) are mechanism plausibility only — different weights,
  different hardware, never a local expectation.
- DEAD-ENDS #29: heap-based MoE top-k is dead (slower at all k≥4 random
  ×1.35–1.57, all ascending ×1.15–3.05; insertion is final shape;
  large-k revisit = threshold-select, needs measured crossover first).
  Router work below starts from insertion select; do not re-propose heap.
- This VM: **7 GB RAM total, 124 GB disk free, 4 vCPU** (measured this
  session). That single fact reorders everything: no Qwen4 quant is
  resident here (Q4 file ~20 GB), shelf cache here is ≤ ~4 GB after
  dense+KV+OS (f≈0.25 scenario A — below even the phone budget), and
  page cache will happily fake "disk" numbers unless benches control
  for it. VM = correctness + synthetic + shelf-mechanics lane;
  Actions (16 GB-class runner, verify) = Q4 resident-ish CI lane;
  Runpod/PC = fair-ratio lane; phone = runs-at-all lane. Any task
  claiming a Qwen4 tok/s must name which of these it ran on.
- Open board rows this lane must dedupe against, not duplicate:
  s442 Qwen4 Q4_K_M download+validate; s659 Qwen4 loader2; s656 MoE
  cache2; s657 Qwen35 hybrid2; s658 Qwen38 loader2; s654 tokenizer
  qwen35 encode; s69+s167 Qwen3-1.7B (s69 notes HF unreachable from one
  cloud session, proxy 403 — download host is a real constraint, P4-08);
  s168 Qwen3-4B; s179 phone Termux (parked); s155 embedding Q6_K row
  dequant (blocked, Jo go-ahead). Refill2 rows s654–s659 are terse
  placeholders: this plan gives each a real spec or a kill reason.

## 1. Invariants (apply to every P4 task; violation = stop)

1. North star unchanged: faster than ggml, **same model, same quant,
   same hardware, same threads, same session interleaved**. Changing
   quant or weights (Q5/Q6/Q8 vs Q4, ternary vs anything, 4-bit
   embedding, packed experts if lossy) creates a new denominator:
   report it as bytes/token or quality-per-byte, never as an engine
   ratio vs Q4_K_M ggml. Lossless repacks (shelf packed form) keep the
   denominator only if bit-identical outputs are proved by gate.
2. Proofs never weakened. New layer types (DeltaNet/hybrid, router,
   shared expert) enter as proved-or-flagged: either the Rattle
   contract story extends, or the task explicitly records
   "unproved surface grew by X" for Jo. Foreign C stays behind the
   existing VNNI trust decision; new C files need their own Jo flag.
3. Hypotheses before, checked after (rule 12), paired labelled benches
   `[machine tN]`, exactness gate before speed gate, A/A spread
   reported. No cross-machine ratios. No upstream Lemonbuds tok/s as
   a prediction.
4. Metadata-driven or it doesn't merge (rule 10): no `if model ==
   qwen4` shape constants in engine; dims/layers/heads/rope/norms/
   expert counts/top-k from GGUF, validated, clean-reject on surprise.
5. Silent-fallback ban: TU-shape fallback, shelf disk-bound regime,
   cache thrash, tokenizer delta — all surfaced in run output/stats.
6. Downloads: only the four authorised Qwen4 quants, hash-verified,
   one at a time, storage plan first (P4-08). Qwen3.5/3.8/ternary/
   any other weights = Jo decision first. Model files never enter git.

## 2. Decision analysis: stepping stones (1.7B/4B) vs straight to 35B

Three routes to first Qwen4 token; they differ in what they de-risk:

- **Route S (stepping stones first):** 1.7B (s69/s167) then 4B (s168),
  both dense Qwen3 Q4_K_M, then Qwen4. De-risks: metadata-driven dims
  at 2 new shape sets (h/ffn/vocab/head changes), RAM scaling, QA/KL
  harness at larger vocab/head share, ggml fair-bench protocol at
  sizes where VM RAM (7 GB) still fits 1.7B (~1.1 GB Q4) and barely
  4B (~2.5 GB Q4 + repack copies — measure, repack roughly doubles
  resident bytes for VNNI types). Does **not** de-risk: MoE router,
  expert tensors, hybrid/DeltaNet layers, shelf, tokenizer delta if
  Qwen4 vocab differs, any quant beyond Q4_K_M. Cost: two download+
  validate+bench cycles (~1–2 days elapsed) before Qwen4 work starts;
  board has carried s69 unassigned with a proxy-403 note, so even the
  download path is unproven.
- **Route D (straight to 35B):** synthetic-shape harness (P4-01..04,
  no download) → Q4_K_M download+metadata audit (P4-08/09) → loader/
  hybrid/router on synthetic + real header (P4-10..15) → first token
  shelf-or-resident on Actions/Runpod (P4-16). De-risks the actual
  unknowns in dependency order; synthetic harness (Lemonbuds rank-18
  practice) catches shape/graph bugs at 0.6B cost. Risk: first real
  file may invalidate scenario A wholesale (E, k, h, m, hybrid ratio,
  tied embedding) — mitigated by making P4-09 a hard gate that
  re-plans shelf/kernel tasks before they start. RAM: VM cannot hold
  it resident; first-token lane is Actions/Runpod/shelf-on-VM.
- **Route P (parallel, recommended):** Route D as critical path;
  1.7B as a *parallel* cheap lane (one agent, VM-resident) purely to
  prove metadata-driven dims + fair-bench protocol at a second dense
  shape; 4B deferred until Qwen4 loader lands or VM RAM question is
  answered, because 4B's marginal information over 1.7B is mostly
  "bigger dense" while its RAM/repack cost on this VM is real.
  1.7B failure modes (shape assumptions in engine.rt) are exactly the
  bugs that would otherwise surface first on the 35B file where
  iteration is 20× slower. Kill criterion for the parallel lane: if
  1.7B needs >1 day of engine surgery, that surgery *is* the Qwen4
  loader work — merge lanes, don't serialise.

Recommendation: **P**, with 4B explicitly re-decided after P4-09
(Jo decision D2). Phone (s179) stays parked until a model fits the
phone story: 0.6B/1.7B dense first, Qwen4 shelf-on-phone only if
G2 hit(f_phone) ≥ 0.6 or Jo accepts ~2 tok/s class (s443 verdict).

## 3. Byte budgets per quant × machine (scenario A until P4-09)

File (pure-bpw lower bound; _M mixes run a few % higher): Q4_K_M
~19.7–21 GB, Q5_K_M ~24.1–25.5, Q6_K ~28.7, Q8_0 ~37.2. Expert pool:
16.3 / 19.9 / 23.8 / 30.8 GB. Active/token: 1.69 / 2.06 / 2.46 /
3.19 GB → DRAM decode ceilings scale inversely; Q8_0 halves Q4
ceilings everywhere. Resident set (dense+shared+router+head, tied
assumed): ~2.5 GB Q4, ~3.1 Q5, ~3.7 Q6, ~4.7 Q8 — untied large-vocab
head adds ~0.7 GB Q6-class (G1 resolves).

| machine | RAM | Q4 mode | Q5/Q6 mode | Q8 mode | fair-ratio? |
|---|---|---|---|---|---|
| VM (this) | 7 GB | shelf f≈0.25, correctness only | shelf f≈0.15–0.2, mechanics only | no (disk+RAM) | no — page-cache + quota |
| Actions runner | ~16 GB verify | shelf f≈0.5 or mmap-resident w/ swap risk | shelf | shelf f≈0.25 | CI smoke only, noisy neighbours |
| Jon PC | 16 GB | shelf f=0.55 (s443 design point) | shelf f≈0.4/0.33 | shelf f≈0.25 | yes if NVMe ≥2 GB/s measured |
| Runpod 8vCPU+ | ≥32 GB pick | fully resident | resident Q5/Q6 | resident/shelf | **primary fair lane** |
| Phone realme | 12 GB | shelf f=0.31, runs-at-all | no | no | no — felt lane only |

Disk: all four quants = ~110 GB > VM free 124 GB once repacks/shelf
packed copies/QA corpora land. Hence P4-08 storage plan: Q4 first,
delete-or-archive decision per quant, never all four on VM at once;
Runpod volume or PC holds the set. Repack copies: VNNI repack of
resident set + cached experts adds up to ~1× cached bytes — budget it
in every RAM claim (repacked expert slot ≠ GGUF expert bytes).

## 4. Tasks

Format: `P4-xx [wave/priority] title — dep: …; files: …; steps: …;
H: hypothesis; gate: …; kill: …; est: median (p10–p90) elapsed;
owner: …; risk: …; board: …; Jo: yes/no`. Estimates are agent-elapsed
hours incl. verification, calibrated to recent rat slices (~10 min for
mechanical PRs, hours for kernel/loader unknowns); p90 = shape surprise.

### Wave 0 — synthetic first, zero downloads (Lemonbuds rank 18)

**P4-01 [W0/P0] Synthetic MoE GGUF generator** — dep: none; files:
`loader/gguf-arena/gen_synthetic.py` (extend), new
`models-synth/qwen4-shape/` (gitignored weights, committed generator+
manifest); steps: emit GGUF with MoE tensor names (`ffn_gate_exps`,
`ffn_up_exps`, `ffn_down_exps`, router `ffn_gate_inp`, shared expert
optional), scenario-A dims scaled down (L=4 E=16 k=4 h=512 m=256) and
a second hostile set (E=96, m=640, h=1536) to break TU assumptions on
purpose; deterministic seed, known-answer logits via Python reference.
H: loader rejects both today with clean, specific errors (not crash/
silent). Gate: generator deterministic (sha stable), reference logits
committed, rejection messages asserted. Kill: if GGUF writer can't
express expert tensors, write raw header+tensor writer — do not skip
to real download. Est: 3h (2–5). Owner: jewel. Risk: inventing tensor
names real Qwen4 doesn't use → mitigated P4-09 diff, names are data.
Board: new; supports s659/s656. Jo: no.

**P4-02 [W0/P0] Synthetic hybrid/DeltaNet layer spec + reference** —
dep: P4-01; files: `docs/design/qwen4-hybrid/`, Python reference in
synth dir; steps: from public Qwen3.5-hybrid description only (no
3.5 download): gated DeltaNet linear-attention recurrence, short conv,
norm placement, layer-type schedule metadata (which layers are
full-attention vs linear), KV/state size per layer type; implement
f32 reference, generate toy weights, known-answer state evolution over
64 tokens. H: state size/token is O(1) for linear layers (no growing
KV) — the whole point; if reference shows otherwise, hybrid story is
wrong. Gate: reference vs hand-derived 2-layer case exact; state bytes
formula stated. Kill: if Qwen4 hybrid form can't be pinned from public
docs, task outputs the question list for P4-09 metadata audit instead
of guessing. Est: 4h (2–8). Owner: quill/claude. Risk: speculating
wrong architecture — labelled as such, P4-09 is truth. Board: s657
spec half; s320 successor. Jo: no (no download).

**P4-03 [W0/P1] Router/top-k synthetic bench (insertion final)** —
dep: P4-01; files: `archive/moe-router-synth/`; steps: insertion
select at E∈{64,128,256}, k∈{4,8,16}, score distributions
(random/skewed/ascending), plus softmax-over-topk vs sigmoid gating
variants and norm-topk on/off as *config*, exactness vs Python.
H: router cost <0.5% of decode step at E=256 k=8 [VM t1] (scores are
E floats/layer vs MBs of expert traffic). Gate: exact top-k sets +
weights vs reference; paired micro labelled. Kill: heap form — dead
#29, not retried; threshold-select only if insertion >1% measured.
Est: 2h (1–3). Owner: jewel. Risk: real gating variant unknown until
P4-09 — config-driven, not hard-coded. Board: new; DEAD #29 cited.
Jo: no.

**P4-04 [W0/P1] Shelf replay simulator (offline, synthetic traces)** —
dep: s443 design; files: `docs/design/qwen4-expert-shelf/replay.py`;
steps: trace generator (uniform / Zipf / topic-shift / temporal-
locality mixes), policies: LFU+aging+admission-on-second-touch (s443),
LRU baseline, Lemonbuds P(needed)/layers-until-reuse eviction,
per-layer quota on/off; output hit(f) curves f∈[0.1,0.9], miss
GB/token, predicted tok/s at disk BW grid. H: LFU+admission ≥ LRU by
≥5pts hit at f=0.31 under topic-shift; Lemonbuds policy ≥ LFU under
temporal locality. Gate: simulator reproduces s443 uniform hit=f
exactly; curves committed. Kill: if no policy beats hit=f+0.05 under
any plausible trace, shelf value rests entirely on G2 real trace —
say so, deprioritise P4-22+. Est: 3h (2–5). Owner: jewel. Risk:
synthetic traces flatter policies; G2 (P4-21) replaces them. Board:
s656 spec half. Jo: no.

### Wave 1 — download + metadata truth (authorised quants only)

**P4-05 [W1/P0] Kernel-existence audit Q5_K/Q6_K/Q8_0 in v20** — dep:
none; files: read-only audit → `docs/design/qwen4-expert-shelf/
KERNEL-MATRIX.md`; steps: what s321/s322 actually landed, which tensor
types v20 dispatches (VNNI types {4,6}; portable path types?), Q6_K
head path, Q8_0 anywhere; matrix quant×{decode,prefill,embedding}×
{VNNI,portable,missing}. H: Q5_K and Q8_0 are missing-or-portable-only
in shipped v20. Gate: matrix with file:line evidence, no assumptions.
Kill: n/a (audit). Est: 1h (0.5–2). Owner: jewel. Risk: planning on
phantom kernels — this task exists to prevent it. Board: s321/s322
history check. Jo: no.

**P4-06 [W1/P1] TU-shape generality audit + fallback contract** — dep:
P4-05; files: `engine-v20-vnni/vnni_decode.c` read, design note;
steps: enumerate every matvec/matmat shape Qwen4 could present
(expert gate/up/down, shared expert, router, DeltaNet in/out proj,
embedding/head at vocab 151936/248320-class, dense attn at h variants)
× rows%16 / cols%256 verdict; define per-tensor fallback: portable
kernel, loud stats counter, no silent slow path; decide padding
alternative (pad rows to 16 / cols to 256 with zero weights — exact,
costs bytes+compute) vs portable fallback per shape class.
H: padding wins when waste <6% bytes; portable wins above. Gate:
shape table + decision rule + synthetic hostile shapes from P4-01
exercised. Kill: global "require friendly shapes" — real file decides.
Est: 2h (1–4). Owner: jewel. Risk: padding breaks bit-identical vs
ggml? No — zero-weight pad is exact in integer dot; prove in P4-17.
Board: new. Jo: flag if new C needed.

**P4-07 [W1/P1] Tokenizer/chat-template delta spec (no download)** —
dep: none; files: `docs/design/qwen4-tokenizer/`; steps: from public
Qwen4/Qwen3.5 cards+config (text only): vocab size, special tokens,
ChatML vs new template, think-block handling, merges format, byte-
fallback; diff vs engine.rt tokenizer assumptions (vocab from
token_embd dims, merges blob, bos/eos bounds-checked). H: vocab grows
(248k-class per Lemonbuds glance note) → head bytes/token and argmax
cost grow ~1.6× vs 151936; template delta is data, not code, if
engine stops hard-coding ChatML. Gate: delta table, each row
code/data/no-change. Kill: if card info insufficient, defer to P4-09
header (tokenizer metadata is in GGUF). Est: 2h (1–3). Owner: claude.
Risk: card ≠ GGUF truth. Board: s654 (qwen35 encode) spec input.
Jo: no.

**P4-08 [W1/P0] Download + storage plan (Q4_K_M first, only)** — dep:
P4-05; files: `docs/design/qwen4-expert-shelf/STORAGE.md`; steps:
source URL pinned (official Qwen HF repo, exact filename+revision),
expected size, sha256 source (HF LFS oid), download host that can
reach HF (s69 proxy-403 lesson: verify reachability with HEAD before
committing a lane), where it lives (VM disk 124 GB free: Q4 ~21 GB
fits, all-four ~110 GB does not with repacks), resume/checksum
tooling, cleanup rule (quant deleted after its bench unless Jo says
keep), never-in-git + .gitignore proof, bandwidth/time estimate.
H: Q4 download+verify ≤1h on chosen host. Gate: plan reviewed,
HEAD request evidence, disk budget table. Kill: downloading Q5/Q6/Q8
in same step — sequential, each gated on previous quant's use.
Est: 1.5h (1–3) + download wall time. Owner: jewel. Risk: wrong
repo/quant naming (Q4_K_M vs Q4_K_S), licence of weights (Qwen
licence — record it, Apache-2.0 code ≠ weights licence). Board: s442
pre-half. Jo: already authorised (rule 10); confirm source repo if
ambiguous = D3.

**P4-09 [W1/P0] Q4_K_M download, hash-verify, metadata audit (G1)** —
dep: P4-08, P4-01; files: `archive/qwen4-metadata-audit/`; steps:
download, sha256 vs LFS oid, parse header+tensor table only (no
inference): arch string, L, h, ffn/m, E, k, shared expert?, hybrid
schedule (which layers DeltaNet vs attention, head dims, conv dims),
rope, norms, vocab, tied embedding?, tensor name set + per-type byte
census (how much Q4_K vs Q6_K vs F32 in the _M mix), expert tensor
layout/strides, tokenizer metadata dump. Rerun s443 `math.py` with
real numbers; diff vs scenario A and vs P4-01/02/07 assumptions;
re-plan deltas listed explicitly. H: real dims within ±25% of
scenario A pool bytes; resident set ≤4 GB Q4. Gate: audit README
with every number sourced from header bytes; H1 verdict. Kill: if
arch is not MoE/hybrid as expected (dense 35B?), stop — shelf plan
void, escalate to Jo before loader work. Est: 3h (2–6) incl.
download. Owner: jewel/quill (host-dependent). Risk: 20 GB download
failure modes; header parse bugs — cross-check with gguf-py/llama.cpp
dump if available. Board: **s442** (this is its spec). Jo: no new
authorisation needed; report H1 verdict to Jo same day.

### Wave 2 — loader + layer graph (synthetic-proved, then real header)

**P4-10 [W2/P0] Metadata-driven arch config (kill qwen3 hard-code)** —
dep: P4-01; files: `loader/gguf-rattle/gguf_parse.rt`,
`engine-v20-vnni/engine.rt` config path; steps: arch string dispatch
table (qwen3 / qwen35-hybrid / qwen4 names as data), per-arch key
prefix, optional keys with validated defaults, expert/hybrid keys
(E, k, shared, layer schedule array), clean-reject unknown arch with
specific error; Qwen3-0.6B regression bit-identical. H: zero perf
delta on 0.6B (config resolved at load). Gate: 0.6B gen_sha
unchanged or delta explained+approved; synthetic P4-01 configs parse;
hostile configs reject. Kill: stringly-typed arch spaghetti — one
config struct, arch = enum + key table. Est: 4h (3–8). Owner: jewel.
Risk: engine.rt shape constants hiding outside config (grep audit
included). Board: **s659** core; s658 loader half. Jo: no.

**P4-11 [W2/P0] MoE tensor-set validation + expert addressing** —
dep: P4-10, P4-09 (names); files: loader + engine load path; steps:
validate expert tensor dims/strides/types per layer, router shape,
shared-expert presence, per-expert byte offset computation (3 strided
reads gate/up/down), alignment checks for pread slots; synthetic
first, real header second. H: expert slices are contiguous strided
(no per-expert header) enabling shelf pread. Gate: synthetic MoE
loads + validates; corrupt-stride synthetic rejects; real Q4 header
validates end-to-end (weights not yet executed). Kill: if layout is
interleaved differently, addressing follows file, design doc updated.
Est: 4h (2–8). Owner: jewel. Risk: type mix inside experts (Q4_K
gate, Q6_K down in _M?) — census from P4-09 decides kernel needs.
Board: s659/s656. Jo: no.

**P4-12 [W2/P0] Router + top-k + weighted expert combine (engine)** —
dep: P4-03, P4-11; files: engine layer graph; steps: router matvec
(E×h, TU-shape per P4-06), gating variant from metadata (softmax/
sigmoid, norm-topk, scaling factor), insertion top-k (DEAD #29),
expert dispatch loop, weighted sum order pinned (deterministic
accumulation order = proof surface), shared expert add. H: router+
combine <2% decode step at real shapes [VM t1 synthetic]. Gate:
synthetic known-answer logits exact vs Python reference; order-of-
summation documented. Kill: nondeterministic combine (parallel
completion order) — banned even if faster. Est: 5h (3–10). Owner:
quill. Risk: gating variant mismatch = silently wrong model; QA gate
P4-26 catches, synthetic variants pre-built. Board: new (s656
adjacent). Jo: no.

**P4-13 [W2/P0] Hybrid/DeltaNet layer implementation** — dep: P4-02,
P4-10; files: engine layer graph, state buffers; steps: gated
DeltaNet recurrence in Rattle (proved-or-flagged per invariant 2),
short conv, qkv/z/beta/alpha projections, state per linear layer
(fixed size), full-attention layers reuse existing KV path, layer
schedule from metadata; synthetic known-answer first (P4-02
reference), then real shapes. H: linear-layer state ≤ a few MB/layer
and per-token cost O(h·d) independent of ctx — long-ctx prefill
advantage vs dense attention is the prize. Gate: synthetic state
evolution exact over 256 tokens; ctx-independence measured (tok/s
flat 128→4096 on synthetic). Kill: if recurrence needs f32 exp/sigmoid
approximations that break exactness vs reference, stop and spec the
numerics contract with Jo — do not quietly approximate. Est: 10h
(6–20). Owner: quill/claude. Risk: biggest unknown in lane; spec
wrongness (P4-02) surfaces here. Board: **s657**; s320 successor.
Jo: flag numerics contract if approximation needed.

**P4-14 [W2/P1] Embedding/head handling at Qwen4 vocab** — dep:
P4-09 (tied? vocab? type?); files: engine embed/head path; steps:
tied vs untied, head type census (Q6_K expected in _M), vocab%16 TU
check, embedding row dequant path (s155 blocked row is the 0.6B
version — reuse or supersede), Lemonbuds 4-bit embedding idea
evaluated as *new-denominator* option only (rank 15 rules), argmax
cost at 248k vocab. H: head is largest single dense traffic item
(~0.7 GB/token Q6 at 248k×2048) — decode ceiling math must include
it, scenario A remainder 0.67 GB says it dominates dense share.
Gate: embed+head exact vs reference rows; bytes/token table updated.
Kill: 4-bit embedding in fair lane — banned, quality-gated branch
only. Est: 3h (2–6). Owner: jewel. Risk: s155 Jo go-ahead fence —
coordinate, don't duplicate. Board: s155 adjacent. Jo: yes if s155
scope touched.

**P4-15 [W2/P1] Tokenizer + chat template for Qwen4** — dep: P4-07,
P4-09; files: engine tokenizer; steps: vocab/merges from GGUF,
special tokens, template as data, think-block policy flag, encode/
decode round-trip on synthetic + real vocab, prompt-format QA cases.
H: encode exact vs HF tokenizer on 1k-case corpus (ids identical).
Gate: round-trip + id-exactness; template rendering diffed vs
reference strings. Kill: hard-coding template in code. Est: 4h
(2–8). Owner: claude. Risk: merges format variant. Board: **s654**
generalised. Jo: no.

**P4-16 [W2/P0] First Qwen4 token (resident, big-RAM host)** — dep:
P4-11..15; files: engine + run script; steps: full forward on
Runpod/Actions with Q4 file resident (mmap or load), greedy 32
tokens, compare vs llama.cpp same file same prompt (token ids +
logits KL), stats: load time, RAM peak, tok/s labelled (not a fair
ratio yet — correctness run). H: top-1 agreement ≥90% over 32 greedy
tokens vs ggml, KL small (threshold set from s430 harness numbers
before run). Gate: agreement/KL gate + no silent fallbacks in stats.
Kill: if agreement fails, bisect by layer vs reference — do not tune
prompts to pass. Est: 6h (3–14). Owner: jewel+quill. Risk: host RAM/
disk provisioning; ggml reference version pin. Board: s442 follow-on,
s659 done-criterion. Jo: Runpod spend if needed = D4.

### Wave 3 — quant kernel matrix (each quant = own denominator)

**P4-17 [W3/P0] Q4_K expert-shape kernels + TU fallback proof** — dep:
P4-06, P4-11; files: `vnni_decode.c/.h`, portable path; steps:
expert gate/up/down shapes through VNNI where TU-legal, padded
variant where P4-06 rule says pad, portable elsewhere; exactness vs
portable reference per shape; paired micro [VM t1] synthetic expert
matvec. H: VNNI expert matvec ≥1.3× portable at m×h shapes (0.6B
precedent). Gate: bit-identical outputs all paths; fallback counter
fires on hostile shape. Kill: new foreign C beyond TU-shape
generalisation without Jo flag. Est: 5h (3–10). Owner: jewel. Risk:
unproved surface growth — record it. Board: new. Jo: flag.

**P4-18 [W3/P1] Q5_K kernel (decode+prefill+embed)** — dep: P4-05;
files: kernel dirs; steps: Q5_K block format (5-bit, scales/mins),
portable first exact, VNNI form if type-generalisation is clean
(type 5 in TU), synthetic shapes; only then Q5_K_M download (P4-08
rules, sequential). H: Q5 bytes/token +22% vs Q4 → decode ceiling
−18% at same BW; kernel efficiency within 5% of Q4_K per byte.
Gate: exact vs reference dequant; paired micro per byte. Kill:
downloading Q5 file before kernel exact on synthetic. Est: 8h
(5–16). Owner: quill. Risk: 5-bit unpack cost eats BW gain.
Board: s321 successor. Jo: download already authorised; timing D5.

**P4-19 [W3/P1] Q6_K generality (experts+head+dense)** — dep: P4-05;
steps: Q6_K already VNNI type 6 for head; verify expert/dense shapes,
prefill matmat form, _M-mix tensors (which tensors are Q6 in Q4_K_M
file — census P4-09); Q6_K full file download gated likewise.
H: Q6 per-byte efficiency ≈ Q4; Q6 file is quality reference for
KL/ppl gates, not speed contender. Gate: exact; census-driven shape
coverage 100% of Q6 tensors in Q4_K_M file. Kill: treating Q6 ratio
vs Q4 ggml as win (invariant 1). Est: 4h (2–8). Owner: jewel.
Board: new. Jo: timing D5.

**P4-20 [W3/P2] Q8_0 kernel + file** — dep: P4-05; steps: Q8_0
simplest format (f16 scale + int8×32), portable exact, VNNI/maddubs
form natural fit; file 37 GB — storage/host plan strictest; role =
near-lossless reference + kernel-efficiency ceiling probe.
H: Q8 kernel highest bytes/s of matrix (no unpack), still slowest
tok/s (3.19 GB/token). Gate: exact; per-byte paired micro. Kill:
Q8 on VM disk alongside other quants (budget §3). Est: 5h (3–10).
Owner: claude. Board: s322 successor. Jo: timing D5.

Quant-matrix summary gate (all of P4-17..20): one table quant×
{decode,prefill}×{VNNI,portable} exactness + bytes/s [VM t1
synthetic shapes], committed before any per-quant fair bench.

### Wave 4 — expert shelf (rank 10; G2/G3 before build)

**P4-21 [W4/P0] Routing trace + hit(f) on real model (G2)** — dep:
P4-16; files: `archive/qwen4-routing-trace/`; steps: instrument
router logging (layer, top-k ids, weights) over ≥10k decode tokens,
mixed prompts (chat/code/math/Hebrew), plus prefill traces; replay
through P4-04 simulator with real trace; hit(f) for LFU+admission,
LRU, Lemonbuds P(needed)/layers-until-reuse; temporal locality
(prev-token set overlap) for speculation decision. H: hit(0.55) ≥
0.65 (locality exists) — s443 go criterion was ≥0.55 at f_PC.
Gate: trace committed (ids only, no prompt text leakage beyond
fixtures), hit(f) curves, policy verdict. Kill: shelf build if
hit(f_PC) < 0.55 and disk <2 GB/s — resident-only Qwen4, say so.
Est: 4h (2–8) + host time. Owner: jewel. Risk: trace host = Runpod
cost; prompt mix bias. Board: **s656** gate half. Jo: D4 spend.

**P4-22 [W4/P0] Disk/compute measurement (G3)** — dep: P4-09; files:
`archive/qwen4-disk-probe/`; steps: sustained pread BW at real expert
size, QD 4–8, cold cache (drop_caches or O_DIRECT where permitted;
page-cache-faked numbers explicitly rejected), on VM disk, Actions,
PC NVMe (Jo-run script), phone UFS (Jo-run, s179-adjacent); MoE
matvec compute ceiling at real shapes per machine. H: VM disk ≥1
GB/s cold at 2.65 MB requests; PC NVMe ≥2.5. Gate: labelled numbers
per machine, method stated, warm/cold separated. Kill: quoting warm
page-cache BW as shelf BW — the classic self-own. Est: 3h (2–6).
Owner: jewel + Jo (PC/phone scripts). Risk: VM disk is network-backed
unknown. Board: s656. Jo: yes for PC/phone runs (scripts prepared).

**P4-23 [W4/P0] Shelf v1: slots, pread pool, LFU+admission, stats** —
dep: P4-21, P4-22, P4-11; files: engine shelf module; steps: fixed
slots (GGUF bytes or repacked bytes — decide: repack-on-load into
slot vs pread-into-slot-then-repack; repack cost per miss measured),
per-layer quota, admission on second touch, LFU aging, pinning,
prefill count-not-admit, `--shelf-stats` JSON (hit, miss GB/token,
stall ms, occupancy), parallel miss issue within layer, resident
set pinned. Bit-identical vs resident run (same file, same prompt,
greedy ids identical) is the correctness gate — shelf must be
lossless by construction. H: VM shelf f≈0.25 decode within 20% of
P4-21-predicted disk-bound ceiling. Gate: bit-identical + stats +
predicted-vs-measured. Kill: mmap shortcut (s443 H6: pread pool
suffices; mmap = page-cache policy we don't want). Est: 12h (8–24).
Owner: quill+jewel. Risk: repack-on-miss CPU cost; slot fragmentation
across quants (v1 = Q4 only). Board: **s656** build half. Jo: no.

**P4-24 [W4/P1] Eviction policy upgrade: P(needed)/layers-until-reuse**
— dep: P4-23, P4-21; steps: Lemonbuds eviction (rank 10): score =
P(expert needed again)/expected layers until reuse, estimated from
trace/profile; A/B vs LFU+admission in replay first, then live.
H: ≥3pts hit at f=0.31 on real trace vs LFU. Gate: replay win
pre-registered, then live bit-identical + hit delta. Kill: policy
that wins replay but needs per-token bookkeeping >1% step cost.
Est: 5h (3–10). Owner: claude. Risk: overfit to trace mix; hold-out
prompts in gate. Board: s656 follow-on. Jo: no.

**P4-25 [W4/P1] Probabilistic early reads + packed expert form** —
dep: P4-24; steps: (a) early reads: predict next-layer/token expert
set (prev-token overlap from P4-21, or router-lookahead), issue
preads during earlier layers, wasted-BW accounting in stats;
(b) lossless packed form (−13.5% upstream claim for slow disk):
repack experts into smaller on-disk form, unpack-on-load exact,
trade CPU for disk bytes; only for disk-bound regime. H: (a) stall
ms/token −30% at hit 0.55 if overlap ≥50%; (b) packed wins iff disk
BW <1.5 GB/s and unpack ≥3 GB/s/core. Gate: bit-identical both;
wasted-read ratio reported; packed exactness proof by round-trip on
every expert in file (offline check). Kill: early reads that evict
useful cache (admission decides, speculation ≠ admission). Est: 8h
(5–16). Owner: quill. Risk: complexity; packed form = new file format
to maintain. Board: new. Jo: flag packed format.

**P4-26 [W4/P2] Persisted profile + warm start; prefill streaming** —
dep: P4-23; steps: per-(layer,expert) counters persisted beside
model, preload top-S on start, cold vs warm first-100-token hit;
prefill chunk policy (≥1024 PC per s443 H5, grouped expert GEMM,
stream buffers separate from decode cache). H: warm start reaches
steady hit within 20 tokens vs ≥200 cold. Gate: bit-identical;
prefill tok/s vs disk ceiling prediction. Kill: profile format
without version/model-hash guard. Est: 6h (4–12). Owner: jewel.
Board: s656 follow-on. Jo: no.

### Wave 5 — QA + fair bench per model/quant

**P4-27 [W5/P0] QA/KL/ppl gate harness per model** — dep: P4-16;
files: extend s430 KL harness; steps: fixed prompt corpus (EN/HE/
code/math), reference = ggml same file; metrics: greedy agreement,
mean KL, top-k overlap, perplexity on held-out text; thresholds
pre-registered per quant (Q4 vs ggml-Q4 tight; cross-quant KL is
quality info, not engine gate); run per quant as files land.
H: Q4_K_M KL vs ggml same-file ≤ s430-class (0.05 mean) — numerics
differences only. Gate: harness one-command, thresholds in repo.
Kill: cherry-picked prompts after seeing results. Est: 4h (2–8).
Owner: jewel. Risk: ggml version drift — pin commit. Board: new.
Jo: no.

**P4-28 [W5/P0] Fair ggml bench protocol Qwen4 (first ratio)** — dep:
P4-16, P4-27; steps: same host (Runpod primary), same Q4_K_M file,
same threads t1/t4/t8, interleaved A/B same session, pp128/pp512/
tg128, A/A spread, RAM/disk regime declared (resident both sides —
shelf-vs-resident is a *capability* comparison, labelled as such,
never the headline ratio), ggml build flags recorded, minutes-long
generate check (rank-18 discipline). H: pre-registered from 0.6B
ratios adjusted for MoE traffic: pp ratio < tg ratio (prefill
matmat gap persists), both <1 initially. Gate: protocol doc +
first labelled ratio with spread. Kill: VM-hosted "fair" Qwen4 ratio
(7 GB RAM, quota, page cache) — banned. Est: 5h (3–10) + host.
Owner: jewel. Risk: Runpod neighbour noise → interleaving + repeats.
Board: new. Jo: D4 spend.

**P4-29 [W5/P1] Per-quant fair benches Q5/Q6/Q8** — dep: P4-18..20,
P4-28; steps: repeat protocol per quant, each vs ggml same quant;
report bytes/token + tok/s + KL together (quality-per-byte frontier
plot); storage sequential per P4-08. H: ratio improves with quant
size (unpack share falls, BW share rises) — if false, kernel
efficiency is the story. Gate: frontier table, no cross-quant ratio
claims. Kill: downloading all quants to bench in one host session
without storage plan. Est: 3h/quant (2–5). Owner: jewel/quill.
Board: new. Jo: D5 timing.

**P4-30 [W5/P1] Shelf-mode capability bench (labelled, not ratio)** —
dep: P4-23, P4-28; steps: PC 16 GB + VM 7 GB shelf decode/prefill,
hit/miss/stall stats, vs ggml mmap on same machine same file (ggml
will page-cache-thrash at 16 GB — that *is* the capability claim,
stated plainly); cold-start time. H: shelf ≥3× ggml-mmap tok/s on
16 GB PC at Q4 (thrash vs managed cache). Gate: labelled capability
table, regime explicit. Kill: quoting as north-star ratio. Est: 4h
(2–8). Owner: jewel+Jo (PC). Board: s656. Jo: PC run.

### Wave 6 — dense stepping stones + phone (parallel lane)

**P4-31 [W6/P1] Qwen3-1.7B Q4_K_M end-to-end** — dep: P4-08 method;
steps: download+sha (host that reaches HF), metadata audit diff vs
0.6B, load/run exactness, QA/KL (P4-27 harness), fair bench [VM t1]
resident (~1.1 GB file, repack budget measured). H: zero engine code
changes needed if metadata-driven claim is true; any change found is
a Qwen4 bug caught cheap. Gate: bit-exact greedy vs ggml ids +
labelled ratio. Kill: >1 day surgery → merge into P4-10 (route P
rule). Est: 4h (2–10). Owner: claude. Board: **s69+s167 merged**
(dedupe: close one). Jo: no.

**P4-32 [W6/P2] Qwen3-4B Q4_K_M (re-decide after P4-09)** — dep:
P4-31, D2; steps: as P4-31; RAM: ~2.5 GB file + repack copies on
7 GB VM — measure peak, may force Actions lane; value = head-share/
ffn-shape scaling data point. H: ratio trend 0.6→1.7→4B predicts
Qwen4 dense-share behaviour. Gate: as P4-31 + RAM peak report.
Kill: if P4-09 shows Qwen4 dense share small, 4B information value
drops — defer behind shelf. Est: 4h (2–8). Owner: claude. Board:
**s168**. Jo: D2.

**P4-33 [W6/P2] Phone lane: 0.6B/1.7B Termux, then shelf verdict** —
dep: s179 unpark, P4-31; steps: Termux build, realme bench labelled
[phone tN], thermal note; Qwen4-on-phone only via P4-21 hit(f=0.31)
+ P4-22 UFS numbers + Jo accept ~2 tok/s class. H: 1.7B decode
phone-class 8–15 tok/s Q4 (DRAM-bound estimate, labelled guess).
Gate: Jo-felt run + labelled numbers. Kill: Qwen4 phone before G2.
Est: 5h (3–10) + Jo device time. Owner: jewel+Jo. Board: **s179**.
Jo: yes (device).

### Wave 7 — ternary branch (GATED, Jo decision D1)

**P4-34 [W7/P2, GATED] Ternary feasibility paper (no download)** —
dep: D1 for anything beyond paper; steps: T-Qwen4-35B-A3B card +
TernaryNet method (text only): weight format (ternary {−1,0,+1} +
scales?), bytes/token (~2 bits/weight class → active ~0.75 GB/token
if 3B active — half Q4 traffic), kernel form (tuple-lookup / sign-
select accumulation, no multiply — CPU-llms ternary #2/#5, rank 2/15),
licence (Apache-2.0 per CPU-LLMS-IDEAS NOTICE summary — verify on
card), quality claims vs original Qwen4 (their KL/ppl, labelled
upstream). H: ternary decode ceiling ~2× Q4 at same DRAM BW *if*
kernel reaches BW bound — quality is the open question, not speed.
Gate: paper with licence verdict + kernel sketch + quality-gate
design. Kill: any download before D1. Est: 3h (2–5). Owner: claude.
Board: new, gated. Jo: **D1**.

**P4-35 [W7/P2, GATED] Ternary synthetic kernel + quality gate design**
— dep: P4-34 + D1; steps: synthetic ternary weights, exact kernel
vs f32 reference, paired micro per byte [VM t1]; quality gate:
KL/ppl vs Q4_K_M Qwen4 and vs Q6_K reference on P4-27 corpus,
threshold pre-registered with Jo (what quality loss buys 2× bytes?);
MTP guesser (Lemonbuds verified upstream) noted as separate lever —
needs MTP head in file, check metadata, acceptance measured, never
assumed. H: synthetic ternary matvec ≥1.6× Q4_K bytes/s. Gate:
exact + micro; quality threshold signed. Kill: quoting ternary
tok/s vs Q4 ggml as engine win (rank 15). Est: 8h (5–16). Owner:
quill. Board: new gated. Jo: **D1**.

**P4-36 [W7/P3, GATED] Ternary download + validate + capability bench**
— dep: P4-35 + D1; steps: P4-08 rules (hash, storage ~9–10 GB
class file fits VM disk, shelf f doubles vs Q4 — phone shelf becomes
plausible), loader format branch, QA/KL gate, labelled capability
bench (own denominator; comparison = quality-per-byte frontier vs
Q4/Q6 points from P4-29). H: phone shelf f≈0.6, decode 4–7 tok/s
class if hit(f) holds. Gate: KL threshold + bit-exact vs reference
implementation if available. Kill: quality gate fail → branch
closes, paper trail kept. Est: 10h (6–20). Owner: jewel+quill.
Board: new gated. Jo: **D1**.

## 5. Critical paths

**To first Qwen4 token:** P4-01 → P4-02 → P4-10 → P4-11 → P4-12 +
P4-13 (parallel) → P4-14/15 → P4-16, with P4-08 → P4-09 feeding real
names/shapes into P4-11..15. Median elapsed ≈ 3–5 agent-days with
2–3 agents parallel; p90 (hybrid spec wrong / gating variant
surprise) ≈ 8–10 days. Long pole = P4-13 DeltaNet. Shortcut that
must not be taken: skipping synthetic (P4-01/02) saves ~1 day and
moves every bug onto a 20 GB file on a rented host.

**To first fair ggml ratio:** above + P4-27 → P4-28. Adds ~1 day +
Runpod session. Ratio is resident-vs-resident Q4_K_M; shelf numbers
(P4-30) are capability, reported separately, always.

**To expert-shelf low-RAM mode:** P4-09 (G1) → P4-16 → P4-21 (G2) +
P4-22 (G3) → P4-23 → P4-30; P4-24/25/26 are upgrades, not blockers.
Median ≈ +3–4 days after first token. Go/no-go at P4-21 hit(f):
below threshold, shelf stops and Qwen4 is a big-RAM-host model —
that is a legitimate outcome, reported as such.

**Parallel cheap lane:** P4-31 (1.7B) runs beside Wave 0–2, one
agent, VM-resident; its bugs feed P4-10. P4-05/06/07 audits are
day-one, no dependencies, do them first.

## 6. What NOT to download yet, and why

- **Q5_K_M / Q6_K / Q8_0 Qwen4** until their kernels are exact on
  synthetic (P4-18..20) and Q4 path works end-to-end: 24+29+37 GB
  of disk (VM free 124 GB) buying nothing but storage pressure;
  sequential per P4-08, each deleted/archived after its bench
  unless Jo keeps it. Authorised ≠ urgent.
- **Ternary T-Qwen4** until Jo D1: not in rule-10 authorisation;
  different weights = new denominator + quality gate + licence
  verify. Paper first (P4-34 needs no download).
- **Qwen3.5 / Qwen3.8 anything** until Jo authorises: explicit fence
  in rule 10; s657/s658 are spec/synthetic rows only until then.
  Hybrid knowledge comes from public docs + Qwen4's own metadata.
- **Qwen3-4B** until D2 re-decision after P4-09: marginal info over
  1.7B, real RAM cost on 7 GB VM.
- **Any second copy / mirror / re-quant** of Qwen4 (Q4_K_S, IQ quants,
  GGUF from third-party re-uploaders): unpinned provenance breaks
  hash-verify and fair-bench denominator; official repo, pinned
  revision only.
- **MTP/draft heads, embedding-only files, LoRAs**: no consumer yet;
  MTP enters via P4-35 metadata check if present in authorised file.

## 7. Jo decisions (flagged, with defaults)

- **D1 Ternary branch:** authorise T-Qwen4 download after P4-34
  paper? Default: paper first, decide on licence+quality-gate design.
- **D2 4B stepping stone:** after P4-09. Default: defer behind shelf.
- **D3 Qwen4 source repo/revision** if official naming ambiguous.
  Default: official Qwen HF repo, pinned revision, LFS sha.
- **D4 Runpod spend** for P4-16/21/28 sessions. Default: smallest
  ≥32 GB RAM host, time-boxed, numbers labelled [Runpod tN].
- **D5 Quant download timing** Q5→Q6→Q8 sequential. Default: Q5
  after P4-28, Q6 as quality reference, Q8 last/optional.
- **D6 Shelf go/no-go** at P4-21 hit(f) + P4-22 disk numbers,
  incl. phone-shelf accept/reject. Default per s443 criteria.
- **D7 New foreign-C / numerics approximations** if P4-13/17 need
  them. Default: none without explicit flag; unproved surface
  recorded per task.

## 8. Board mapping / dedupe actions

s442 = P4-08+P4-09 (spec now written; keep row, attach). s659 =
P4-10+P4-11+P4-16 done-criterion. s656 = P4-04+P4-21..24+P4-30.
s657 = P4-02+P4-13 (synthetic only, no 3.5 download). s658 =
P4-10 arch-table half only until 3.8 authorised — else close as
spec-only. s654 = P4-15. s69+s167 merge into P4-31 (close one as
duplicate). s168 = P4-32 gated D2. s179 = P4-33. s155 coordinate
with P4-14, don't duplicate. New rows needed: P4-01,03,05,06,12,
17..20,25..29,34..36(gated). Every new row note must state north-
star mechanism (rule 7 refill discipline) + hypothesis gate; ternary
rows carry D1 fence in note text so no agent "helpfully" downloads.

## 9. Top risks, plainly

1. Real Qwen4 ≠ scenario A (E/k/h/m/hybrid ratio/tied head): P4-09
   is the re-plan gate; all shelf/kernel estimates before it are
   parametric. 2. DeltaNet numerics/spec (P4-13) is the long pole
   and the proof-surface risk. 3. VM RAM 7 GB makes every Qwen4
   number host-dependent; page cache will lie about disk — P4-22
   method discipline is load-bearing. 4. TU-shape hostility
   (rows%16/cols%256) could push expert matvecs to portable path
   and halve decode — P4-06/P4-17 quantify before promises.
   5. Denominator drift in reporting (quant/ternary/shelf vs fair
   ratio) — invariant 1, checked in every bench README.
   6. Download provenance/licence sloppiness — P4-08 pinning.
