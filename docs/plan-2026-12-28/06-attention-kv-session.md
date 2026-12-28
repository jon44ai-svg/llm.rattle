# Lane 6 — Attention / KV / long-context / session (planning only)

Base: `origin/main adbfb77`, shipped `engine-v20-vnni`, Qwen3-0.6B Q4_K_M.
Board 570 done / 92 todo / 1 doing / 6 blocked. This lane plans, builds
nothing. Owner abbreviations: J=Jewel lane agent, Q=any quiet-bench agent,
Jo=decision only. Estimates are agent wall-clock incl. bench+writeup,
median [p10–p90], assuming quiet VM when stated; contention is the
dominant variance, not code.

## 0. Ground truth and non-negotiables

- Shape: 28 layers × 8 KV heads × d128 × K+V. f32 KV **229,376 B/token
  (224 KiB)**, f16 **114,688 B/token (112 KiB)**, exact arithmetic
  (`docs/KV-AUTO-THRESHOLD.md`); RSS deltas measured −229 MB @ctx2048,
  −459 MB @ctx4096 [VM t1] match the identity — no hidden second cache.
  KV is sized `cap = prompt + gen`, not `context_length`.
- `--kv f32` default, bit-identical, gen_sha `6f9867799d6f`; `--kv f16`
  opt-in, gen_sha `4a9dee8c4031`; `--kv auto` opt-in, T=4096, resolved
  once pre-allocation, banner prints resolved mode, explicit flag wins.
  f16 ids diverge from f32 (gen idx17 pp128) — numerics change is the
  real cost of any KV mode switch, never a silent default.
- f16 quality: real-KV cos_min 0.99999, KL ~7e-6 (s203); ppl no
  measurable degradation, 8 texts/2,605 tokens (s204); ppl byte-identical
  f32/f16/auto (s351). Short-ctx f16 speed cost is real: paired decode
  0.991 [0.942,1.024] / 0.954 / 0.960 [VM t1] (s272/s296/s332) →
  **dead-end #19: f16 default-on at short ctx**. Long-ctx f16 speed is
  still unmeasured: four memory-blocked honest no-runs (s336,
  MemAvailable 0.27–0.48 GiB < 1.59 GiB need), s420 parked again at
  0.55 GiB peak. This is the lane's oldest owed number.
- Dead in tested form, do not re-propose unchanged: per-row Q8 KV
  (**#8**, K outlier channels amax p99≈230, cos_min 0.34–0.43, KL_max
  1.2–1.7; tail128 does not rescue it, cos_min 0.80–0.81, s422 control);
  kchan128 as speed lever (**#9**, 59,136 B/token, 0.87× ctx1024 /
  0.92× ctx4096 vs f16 [VM t1 contended], bytes-only fallback ctx≥16k);
  exact KV-slab reuse (**#14**, best slab 0.70–0.81× vs cur, gate ≥1.3×;
  s464 kvouter neutral, s502 qreg 0.86× ctx480 / ~1.03× ctx1984
  contended — reopen only as documented-order broadcast-GEMM);
  attention/weight software prefetch (**#5**, attn prefetch 0.916×
  ctx1024 / 0.992× ctx4096; touch-prefetch micro 1.06–1.17 contended
  challenges but does not reopen — engine bench owed, lane 5/2 owns it);
  online/block-online softmax (**#24**, 0.71–0.87× / 0.83–0.96× vs
  pairfused ctx128–8192, register spills; reopen only d-split form);
  f16 + f32 recent tail (**#25**, wrong end — error sits in early K/sink
  positions; surviving form is f32 K-head 32–128 + f16 elsewhere,
  KL_mean ~0.47× all-f16 at head128, ctx~1.1k proxy, s499/s610).
- Surviving prototypes, none promoted: per-dim q8 + f16 tail (s422,
  `archive/perf-kvq8tail/`: K per-(layer,head,channel,128-block) scale,
  V per-row scale, tail T∈{128,256,512}; cos_min 0.9980–0.9989,
  KL_max 1.1–1.2e-3 vs f16 on prose+code ctx≈1.1k; 58,240 B/token q8
  region, 60,004 avg @ctx4096 tail128 = 1.91× smaller than f16;
  V-chan128 variant FAILS cos 0.955–0.960 — V stays per-row);
  prefix/session reuse (s418 modelled 14.8–16.2× wall repeated 512
  prefix, memcmp-identical; s424 in-process session turn-2 prefill
  4.97× paired [VM t1] contended, identical continuation ids);
  f32 K-head hybrid (above). All three are promotion/confirm packets,
  not new kernel research.
- Lemonbuds CPU-llms (Apache-2.0; `docs/CPU-LLMS-IDEAS.md` ranks 6–8,
  11; HF T-Qwen4-35B-A3B card: 131,671 ctx writing 46–47 tok/s
  upstream): exact prefix reuse (methods #15), per-dim q8 old + f16
  tail, 128K ctx in 1 GB upstream (methods #6, `far.h`), sampled
  attention — 4-bit key halves estimate weights, ~547/131k positions
  sampled with inverse-odds correction, heavy hitters exact, upstream
  loss +0.002±0.0014 prose, scrambled-randoms + adversarial-text caveat
  (methods #7, `older.h`/`search.h`), context save/load in seconds vs
  minutes at 126k (methods #9), cache repair after edits via per-token
  attention notes, approximate with refresh (methods #9b). **Upstream
  numbers never transfer**: 27–35B ternary/3-bit on Xeon-AMX/M1 vs
  0.6B Q4_K_M on this VM. Mechanisms transfer; ratios do not. Any port
  of code (vs reimplementation from the idea log) owes Apache-2.0 §4:
  licence text, retained notices, changed-file marks, `NOTICE`
  reproduction (+MIT notice if derived from `patches/`). Default route:
  reimplement in Rattle, cite the CPU-llms file in the experiment dir.
- North star is cold single-prompt pp/tg vs ggml. Session, long-ctx,
  and memory wins are labelled separately and **never** quoted as
  pp/tg movement. Attention share at pp128/tg128 is small (matmat
  modelled 79.9% pp / 85.9% decode, s410), so most of this lane is
  product/memory value; the few north-star items are priced as such.

## 1. Memory budget tables (exact arithmetic, Qwen3-0.6B)

KV MiB by cap (prompt+gen). Weights repacked ≈436 MiB dominate below
ctx2048; f32 KV dominates above ctx4096.

| cap | f32 | f16 | q8tail128 avg* | K-head128+f16† | sampled-attn index‡ |
|---:|---:|---:|---:|---:|---:|
| 512 | 112 | 56 | ~83 (tail-heavy) | ~63 | n/a |
| 1024 | 224 | 112 | ~69 | ~119 | n/a |
| 2048 | 448 | 224 | ~124 | ~231 | n/a |
| 4096 | 896 | 448 | ~234 | ~455 | n/a |
| 8192 | 1792 | 896 | ~461 | ~903 | ~+8 |
| 16384 | 3584 | 1792 | ~916 | ~1799 | ~+16 |
| 32768 | 7168 | 3584 | ~1827 | ~3591 | ~+32 |
| 131072 | 28672 | 14336 | ~7280 | ~14343 | ~+128 |

\* 58,240 B/token q8 region + tail128 at 114,688 B/token spread over
cap; 60,004 B/token @4096, 58,461 @32768 (s422 exact). † 128 head
tokens K at f32 instead of f16: +128×28×8×128×2 B = +7 MiB flat,
independent of cap (head256: +14 MiB). ‡ 4-bit key halves: 28×8×64
nibbles = 7,168 B/token K-sketch, only if sampled attention (P6-20)
is ever built; heavy-hitter exact set is a subset of existing KV.
Read: at ctx32k, f32 KV (7 GiB) is unshippable on this VM/phone class;
f16 (3.5 GiB) is the floor today; q8tail (1.8 GiB) is the only
measured-quality path under 2 GiB; sampled attention does not reduce
KV bytes at all unless paired with q8tail/eviction — it reduces
attention *reads*, a different budget. Do not conflate.

Attention read traffic per decode token = full KV size above (K+V
streamed once per token, GQA-shared): f16 @ctx4096 reads 448 MiB/token
for attention alone vs ~436 MiB weights — at ctx≥4096 decode becomes
KV-streaming-bound in bytes even if kernel-bound today at ctx128
(s118: triad 38.10 GB/s [VM t1], ceiling ~97 tok/s at short ctx).
That crossover is why s420/P6-01 matters and why short-ctx ratios
must not be extrapolated.

## 2. Ranking — two axes, kept separate

**North-star (cold pp/tg vs ggml):** (1) P6-07 broadcast-GEMM prefill
attention — only lane item with a plausible pp128/pp512 share;
(2) P6-08 decode attention partition/head-split at ctx≥2048 — tg at
long ctx only, zero at tg128; (3) P6-04 auto-threshold re-price
post-VNNI — protects tg from a wrong default, moves nothing itself;
(4) P6-03 K-head hybrid — quality insurance enabling f16 earlier,
speed-neutral by construction. Everything else: **0.00× cold pp/tg**,
stated plainly in each task.

**Product/session/memory:** (1) P6-11/12 prefix session promotion —
largest measured wall win in repo (14.8–16.2× modelled, 4.97×
measured turn-2), exact; (2) P6-01 s420 closure — unblocks every
long-ctx decision below; (3) P6-14/15 context save/load exact —
seconds-vs-minutes at long ctx, exact; (4) P6-05/06 q8tail engine
flag — halves f16 bytes again at ctx≥4k, approximate, Jo-gated;
(5) P6-16 cache repair — approximate, only after save/load exists;
(6) P6-20 sampled attention — only if Jo states a ctx≥32k target.

## 3. Waves

- **W0 (close owed numbers, no new surface):** P6-01, P6-02, P6-04.
- **W1 (exact, promotable):** P6-03, P6-11, P6-12, P6-13, P6-14.
- **W2 (kernel forms, exact):** P6-07, P6-08, P6-09, P6-10.
- **W3 (approximate, Jo-gated):** P6-05, P6-06, P6-16, P6-17.
- **W4 (only on stated long-ctx/Qwen4 target):** P6-18…P6-24.
Parallelism: W0 benches need a quiet/idle VM — serialise them, do not
run beside other lanes' benches (contention already killed s420 four
times). Code tasks (P6-11/14) parallelise freely; their benches queue
behind W0's quiet window.

## 4. Standard gates (referenced as G-EXACT / G-APPROX / G-BENCH)

- **G-EXACT:** gen_sha bit-identical to the relevant pin (f32
  `6f9867799d6f`, f16 `4a9dee8c4031`, or a new pin recorded in the
  same PR with transform regeneration); QA corpus ids unchanged;
  `--score` path checked; boundary caps T−1/T/T+1 where a threshold
  exists. Any bit difference = fail, not "close".
- **G-APPROX** (any numerics-changing KV/attention): pre-registered
  thresholds, all vs `--kv f16` (not f32 — f16 is the incumbent
  approximate mode): attention-replay cos_min ≥0.99 and KL_max ≤1e-2
  on prose+code real-KV dumps at ctx≈1k **and** ≥4k; engine ppl ΔNLL
  ≤ +0.01 vs f16 on the 8-text/2,605-token corpus extended with a
  ≥4k-token text; mean KL vs f16 ≤2e-3 with top-4 KL-mass share
  reported, never trimmed (dead-end #30); QA ids ≥27/30 identical to
  f16 with every divergence listed; banner + flag name must say
  approximate (`--kv q8tail` etc.), never reachable via `auto`
  without a separate Jo decision. Fail any one = do not ship flag.
- **G-BENCH:** hypotheses written before running (rule 12); paired
  AB/BA alternating rounds, same minutes, `taskset` pinned, loadavg +
  MemAvailable recorded per round, label `[machine + threads]` on
  every number; A/A control ratio must straddle 1.0 within ±2% or the
  session is void; report median + range, never best round; contended
  results labelled contended and never used for promotion. Memory
  gate: refuse to start below the task's stated MemAvailable floor —
  an honest no-run beats a contended number (s420 precedent).

## 5. Tasks

Format: wave/priority · depends · files · steps · hypothesis (pre-register
verbatim) · gate · kill · estimate · owner · risk · board map · Jo flag.

### P6-01 — s420 closure: long-ctx KV-f16 speed, ctx4096 (+8192 if RAM allows)
W0/P0 · dep: quiet VM window (MemAvailable ≥1.59 GiB ctx4096, ≥3.2 GiB
ctx8192) or Colab · files: `archive/perf-longctx-kvf16/` (new evidence),
no engine change · steps: (1) script the bench so it self-refuses
below the memory floor and records MemAvailable/loadavg per round;
(2) paired AB/BA f32 vs f16, pp4096+tg128 and pp1024+tg512 shapes,
≥7 rounds, A/A control; (3) RSS sampled per mode vs §1 table;
(4) same script rerun at ctx2048 to locate the crossover, ctx8192
only if floor met. · H: f16 decode ≥1.05× f32 at ctx4096 (KV stream
448 vs 896 MiB/token, attention now ≥ weights bytes) and ≥1.0× at
ctx2048; prefill f16 ≥1.0× both. Falsified if decode <1.0× at 4096 —
then f16 is memory-only at every ctx and auto T is a RAM policy, not
speed. · Gate: G-BENCH; gen_sha pins unchanged both modes. · Kill:
two quiet sessions straddling 1.0× at 4096 → record "speed-neutral,
memory-only", close s420, feed P6-04. · Est 45m [25m–2h, mostly
waiting for quiet] · Q · risk: VM never idles → Colab fallback needs
notebook rule-11 currency check first. · Map: **s420** (closes it).
Jo: no.

### P6-02 — Context scaling curve 128…32k: pp / decode / RSS model
W0/P1 · dep: P6-01 script · files: `docs/CTX-SCALING.md`,
`archive/bench-ctx-scaling/` · steps: sweep cap ∈ {128,512,1024,2048,
4096,8192,16384,32768} × {f32 where RAM allows, f16}, pp=cap−128,
tg128, paired vs previous cap (not vs ggml — ggml long-ctx arm is
lane 1/2's call, add only if they ask); fit decode ms/token =
a + b·ctx, report b per mode (KV-stream cost/token/ctx) and the ctx
where attention bytes = weight bytes; RSS vs §1 identity at each cap,
flag any cap where RSS − identity >5%. · H: b_f16 ≈ 0.5×b_f32 ±20%
(byte-proportional), a unchanged ±3%; RSS identity holds ≤32k.
· Gate: G-BENCH (contended caps labelled, curve fit on quiet caps
only); model predictions stated for ctx65536 as extrapolation, not
measurement. · Kill: none — measurement task; if RAM caps at 8192,
publish partial curve + exact byte model, mark 16k/32k modelled.
· Est 90m [45m–3h] · Q · risk: 32k f16 needs 3.5 GiB KV + weights —
likely Colab/idle only; do not OOM the shared VM. · Map: **s614**
(longctx RSS model, absorbs it), feeds s615. Jo: no (Colab spend, if
any, is Jo's).

### P6-03 — f32 K-head hybrid candidate (`--kv f16head128`)
W1/P1 · dep: none (proxy exists s499) · files: candidate dir
`perf-kv-f16head/` transform from `engine-v20-vnni/engine.rt`, never
edit shipped in place · steps: (1) flag `--kv f16head{32,64,128,256}`:
first H positions' K stored f32, all else f16 (V all f16); allocation
split so head region is a separate small buffer (stride unchanged for
the f16 body); (2) attention reads head K via f32 path, body via
`kv16_load`; (3) replay-quality on s422 dumps + engine ppl/QA;
(4) paired speed ctx1024/4096 vs f16 (expect neutral: +7 MiB flat).
· H: KL_mean ≤0.6× all-f16 at H=128 (proxy said 0.47× ctx~1.1k),
cos_min ≥ all-f16, decode paired 0.99–1.01× vs f16 [VM t1]. · Gate:
G-APPROX vs f16 (it is numerics-changing vs both pins; new gen_sha
pin recorded); speed ≥0.99× f16. · Kill: KL_mean >0.8× f16 at H=256
or speed <0.98× → close, f16 stands alone. · Est 2h [1–4h] · J ·
risk: head/body branch in inner loop costs more than bytes suggest —
measure, don't assume. · Map: **s610**. Jo: **yes** — shipping any
new approximate KV flag, and whether head-hybrid may ever be an
`auto` resolution, is Jo's approx-vs-exact call.

### P6-04 — `--kv auto` threshold re-price post-VNNI (T=4096 vs 2048/8192)
W0/P1 · dep: P6-01 (+P6-02 crossover) · files: `docs/KV-AUTO-THRESHOLD.md`
append, `archive/bench-s504-kv-threshold/` evidence · steps: VNNI
shrank matvec time, so attention/KV share at fixed ctx rose — re-derive
T from P6-01/02 crossover ctx where f16 decode ≥1.0×, not from the
pre-VNNI s504 contended data; price three policies (keep 4096, lower
2048, raise 8192) on: speed at T, RAM saved at T, surprise surface
(ids diverge above T). Also settle cap definition edge: `cap` uses
prompt+gen; score mode uses text length — verify both paths resolve
identically at boundary. · H: crossover ctx ≤4096 post-VNNI (KV share
up), so T=4096 is speed-safe; T=2048 only if P6-01 shows f16 ≥1.0×
at 2048 quiet. · Gate: G-EXACT boundary T−1/T/T+1 banner+RSS; no
default change in this task. · Kill: crossover >8192 → recommend
raise T or drop auto speed claim, keep as RAM policy. · Est 40m
[20–90m] · J · risk: re-pricing on contended data — refuse, wait for
P6-01. · Map: **s615** (auto threshold cap2048, reframed: 2048 is a
hypothesis, not a target). Jo: **yes** — T value and any default flip
(f32→auto) are Jo's; this task only prices them.

### P6-05 — q8tail engine flag (`--kv q8tail128`), flag-only candidate
W3/P2 · dep: Jo approx go-ahead; P6-01 for ctx4096 bench slot ·
files: candidate `perf-kvq8tail-engine/` from v20 transform;
`archive/perf-kvq8tail/` prototype is the spec · steps: (1) implement
exactly the s422 form: K per-(layer,head,channel,128-block) symmetric
q8, V per-row q8, f16 tail128 (effective tail 128–255, block-aligned
ageing), f16 scales; block quantizes only when fully aged out, scales
from that block only (no future leakage); (2) decode attention:
q8 region dequant-on-read with per-channel K scales (integer dot is
forfeited — s203 caveat, measure the cost); (3) prefill writes f16
tail, ageing conversion amortised per block; (4) `--kv q8tail{128,256}`
only, never `auto`. · H: bytes 60,004/token @ctx4096 exact; quality
passes G-APPROX (proxy cos_min 0.998, KL_max 1.2e-3 ctx1.1k);
decode speed 0.85–1.0× f16 @ctx4096 [VM t1] (half the bytes, scalar
scale multiply per channel) — speed win is *not* predicted, bytes
win is. · Gate: G-APPROX full (incl. ≥4k replay + ppl) + paired
ctx4096 speed reported whatever it is. · Kill: G-APPROX fail at 4k,
or decode <0.80× f16 @4096 (then bytes-only for ctx≥16k targets,
document and park). · Est 4h [2–8h] · J · risk: per-channel scale in
inner loop destroys vectorisation (cf. dead-end #3 pattern); ageing
conversion bug = silent quality loss — unit-test block boundary
positions 127/128/255/256 explicitly. · Map: **s611** (q8tail engine
confirm). Jo: **yes, gating** — approximate KV in shipped engine.

### P6-06 — q8tail speed form: scale-hoisted attention kernel
W3/P3 · dep: P6-05 measured <1.0× · files: same candidate dir ·
steps: hoist per-channel K scale into Q once per (head,block):
score = Σ_d (q_d·s_d)·kq_d — exact same arithmetic order? No:
reassociation changes bits vs P6-05; that is fine (already
approximate) but needs its own G-APPROX rerun. V dequant: per-row
scale factors out of Σ p·v. Try block-major KV layout (P6-09) so a
128-block's scales sit beside its data. · H: recovers to ≥0.95× f16
decode @ctx4096, ≥1.0× @ctx16384 where bytes bind. · Gate: G-APPROX
rerun + G-BENCH paired vs P6-05 form and vs f16. · Kill: <0.90× f16
@4096 after hoist → q8tail stays bytes-only, close speed form
(cf. kchan128 #9 precedent). · Est 3h [1.5–6h] · J · risk: Q-rescale
overflow for outlier channels (amax p99≈230) — check f32 range on
real dumps first. · Map: extends s611; new row if P6-05 lands. Jo: no
(beyond P6-05 approval).

### P6-07 — Prefill attention broadcast-GEMM (documented order)
W2/P1 (lane's only north-star pp item) · dep: profile showing prefill
attention share at pp512 post-VNNI ≥3% (else don't build) · files:
candidate `perf-attn-bcast/`, reopen condition of dead-end #14 ·
steps: (1) profile first: attention share pp128/pp512/pp2048 [VM t1];
(2) form: K transposed once per (layer,head) into [d][ctx] panel,
scores = Q-panel × K-panel as GEMM vectorised over positions,
accumulation order over d documented and fixed (order change vs
shipped pair-share ⇒ numerics change ⇒ new pin + G-APPROX-lite:
KL vs shipped ≤1e-5 mean, ids identical on QA, or prove order-equal
and claim G-EXACT); (3) softmax rows + P×V same panel discipline.
· H: ≥1.3× attention-component vs shipped at pp512 (the #14 gate),
≥1.02× whole-prefill pp512; at pp128 expect ≤1.01× whole — say so.
· Gate: component + whole-prefill paired [VM t1], exactness as above.
· Kill: profile share <3% pp512, or component <1.15× → close #14
permanently, record. · Est 5h [2–10h] · J · risk: transpose cost eats
gain at small ctx (slab lesson); VNNI prefill may have already shrunk
attention share below relevance — profile decides. · Map: **s613**
(slab qreg close — this task either supersedes it with the broadcast
form or closes it), s567 (kvouter quiet pp512: run its quiet bench
as step 1 evidence, don't duplicate). Jo: no, unless order change
needs approx approval (flagged in gate).

### P6-08 — Decode attention partition / head-split (ctx≥2048 tg)
W2/P2 · dep: P6-02 curve (attention share at ctx2048/4096 decode) ·
files: candidate `perf-attn-partition/` · steps: split KV positions
across threads (t2/t4) with per-partition partial softmax merged in
fixed order (merge order documented; bit-identical to t1 only if
merge reproduces t1 order — otherwise new pin per thread count,
labelled); head-split variant: whole KV heads per thread (8 heads,
GQA groups intact) — no merge, bit-identical by construction, load
balance is the question. Compare both at ctx2048/4096, t1/t2/t4.
· H: head-split t4 ≥1.6× attention-component @ctx4096, whole-decode
≥1.15× at ctx4096, ~1.0× at ctx128 (matvec-bound); position-split
wins only if merge cost < imbalance cost. · Gate: G-EXACT for
head-split; G-BENCH labelled [VM t1/t2/t4] separately, never compare
across thread counts as if same machine budget vs ggml t1. · Kill:
whole-decode <1.05× @4096 t4 → attention threading parked until
ctx≥16k target. · Est 4h [2–8h] · J · risk: false sharing on KV
block boundaries; threadpool dispatch share re-measure (dead-end #11
was t2 dispatch 0.09% — recheck at attention granularity). · Map:
**s598** (decode attn partition). Jo: no.

### P6-09 — KV block layout (paged/blocked KV, stride-free growth)
W2/P2 · dep: P6-11 session design (growth past cap is its blocker) ·
files: candidate `perf-kv-block/`, design note first · steps:
(1) design: block = 128 positions × [L][NKV] slab, block table per
session, attention iterates blocks (inner loop unchanged within
block); quantify indirection cost model; (2) prototype f16 only;
(3) paired decode/prefill ctx1024/4096 vs contiguous; (4) growth:
append block = O(1), no realloc-copy (today stride=cap bakes layout,
growth needs full copy). · H: ≤1% decode cost @ctx4096 vs contiguous,
prefill ≤2%; growth copy eliminated (modelled: realloc at cap4096
copies 448 MiB f16 ≈ 12ms at triad rate — per growth event, session
only). · Gate: G-EXACT (layout only, arithmetic order unchanged —
prove it) + G-BENCH. · Kill: >3% decode cost → keep contiguous +
realloc-copy for sessions, document. · Est 4h [2–8h] · J · risk:
block iteration breaks HW prefetch stream (dead-end #5/#26 lesson:
clean sequential streams matter) — 128-position blocks keep streams
long; measure. · Map: **s619** (kv block layout). Jo: no.

### P6-10 — KV write/read micro-bundle (kvwrite bundle, cvtph read, convert guard, rope-fuse)
W2/P3 · dep: profile share of KV write+convert in pp/tg · files:
candidate `perf-kv-micro/` · steps: one bundled candidate, four
sub-forms measured separately, ship only winners: (a) f32 KV write
bundling (s616): wider stores / store-pair for K+V append; (b) f16
read via cvtph-class widening (s617) vs current `kv16_load` path —
check what Rattle codegen emits today first (dead-end #23: f16
resident load was 0.42× via only widening path — this may already be
closed; verify before building); (c) f16 convert guard (s618):
s277 inf/NaN exhaustive-65536 guard cost in hot path, branchless
form; (d) RoPE+KV f16 fuse (s606): write f16 directly from RoPE
output, skip f32 staging. Plus s607 softmax-denominator micro and
s623 attn guard tier0 as profile-checked riders. · H: bundle ≤1%
whole-decode, ≤2% prefill; individual forms may null — bundle-only
shipping rule (dead-end #28 precedent). · Gate: G-EXACT each form
(f16 forms vs f16 pin), G-BENCH paired, disassembly check that the
intended instruction actually emits. · Kill: profile share <1% →
close all four rows as priced-null, no build. · Est 3h [1–6h] · J ·
risk: micro-fusion destroying vectorisation (#3 pattern). · Map:
**s616, s617, s618, s606, s607, s623** (six rows, one candidate).
Jo: no.

### P6-11 — Prefix session API: promotion packet (exact)
W1/P0 product · dep: P6-09 design decision (growth) or accept
realloc-copy v1 · files: candidate from `archive/perf-session-s424/`
transform onto v20; `docs/SESSION-API.md` · steps: (1) API contract:
`session = new(model, kv_mode, cap_hint)`, `turn(ids, gen) -> ids +
{reuse, suffix, prefill_ms}`, model/kv-mode fixed per session
(changing either invalidates — hard error, not silent reset);
(2) exactness contract: reuse = min(lcp(session_fed_tokens, turn_ids),
turn_len−1), fed-token accounting (final sampled token not fed —
s424 invariant), suffix prefill overwrites from divergence, causal
attention never reads stale KV; chunk-invariance of suffix prefill
must be *proven by test* at chunk boundaries (reuse ∈ {0,1,31,32,33,
127,128,129} × divergence probes), not assumed from v8 claim;
(3) invalidation: explicit `reset()`, cap growth (realloc-copy v1 /
blocks if P6-09 lands), RNG continues across turns (documented),
`--score`+session rejected; (4) multi-turn: ≥8-turn chat soak,
turn-k reuse accounting vs full-prefill control ids every turn;
(5) bench: turn-2+ prefill skip paired quiet [VM t1] at prefix
512/2048 (s424 contended 4.97× at 159-token reuse is the floor
evidence, not the claim). · H: ids identical to full-prefill control
every turn/shape; prefill skip ≥8× at 512-prefix/32-suffix quiet.
· Gate: G-EXACT (vs full-prefill control, greedy + seeded sampling)
+ G-BENCH. · Kill: any id divergence not traced to a fixable
chunk-order bug → session stays candidate, publish divergence case.
· Est 4h [2–8h] · J · risk: suffix chunk lane-count changes matmat
accumulation order (s424 H1 risk) — the boundary test matrix exists
to catch exactly this. · Map: **s612** (prefix session integrate).
Jo: **yes** — promotion into shipped engine + API shape; candidate
work itself ungated.

### P6-12 — Cross-request prefix cache (shared system-prompt KV)
W1/P2 product · dep: P6-11 · files: design + candidate
`perf-prefix-cache/` · steps: s418 modelled 14.8–16.2× wall for
repeated 512 prefix (copy+hash measured, recompute modelled) —
in-engine version: hash token prefix (exact token-id hash, no
fuzzy match), cache KV slab for pinned prefixes (system prompt),
copy-on-write into session or share read-only with suffix in
separate blocks (needs P6-09); eviction LRU by bytes with hard cap;
memcmp verification mode in tests (hash collision = wrong KV =
silent corruption: store full token ids, verify on hit in debug,
hash is index only). · H: hit path ≥10× wall vs cold prefill at
512 prefix quiet; miss overhead ≤1% cold pp. · Gate: G-EXACT
(hit ids == cold ids), collision/adversarial-prefix tests (same
hash bucket, divergent ids; prefix-of-prefix; empty prefix).
· Kill: copy cost at 2048 prefix eats >50% of saving and P6-09
sharing unavailable → park until blocks land. · Est 4h [2–8h] · J ·
risk: unbounded cache growth = RAM leak in long-lived process —
byte cap is part of gate, not follow-up. · Map: extends s612/s418;
new row on P6-11 landing. Jo: **yes** if it ships (memory policy);
candidate ungated.

### P6-13 — Session soak + failure-mode suite
W1/P2 · dep: P6-11 candidate · files: `perf-session-s424/` successor
tests, CI wiring proposal · steps: scripted multi-turn corpus
(≥50 turns, mixed divergence points, stop-token turns, gen=1 turns,
turn longer than cap_hint, kv f32/f16/auto sessions), each turn
checked vs fresh-process full-prefill control; fault injection:
truncated ids, reuse > fed, cap overflow mid-decode. · H: zero id
divergences; every fault = clean error, no panic/corruption.
· Gate: suite green in CI time budget (state seconds; long-ctx arms
nightly/manual, not per-PR). · Kill: n/a — if suite can't run in
budget, shrink shapes, never drop the control comparison. · Est 2h
[1–4h] · J · risk: CI memory at ctx4096 arms — cap shapes to VM.
· Map: part of s612 promotion packet. Jo: no.

### P6-14 — Context save/load: exact format + versioning + hash
W1/P1 product · dep: P6-11 session object · files: `docs/KV-SAVE-FORMAT.md`,
candidate `perf-kv-saveload/` · steps: (1) format v1: header {magic,
format_version, engine_version, model_id = sha256 of GGUF header+
tensor table (not filename), arch shape {layers, nkv, d, rope params},
kv_mode, cap, fed_len, token ids (full, for verify), rng state},
payload = raw KV bytes in layout order, footer = sha256(payload);
(2) load: verify magic/version/model hash/shape/kv_mode — any
mismatch = refuse with named reason, never best-effort; verify
payload hash before first use; token ids must match caller's claimed
prefix or load is rejected (stale-context guard); (3) atomic write
(tmp+rename), fsync policy stated; (4) bench save/load wall at
ctx4096/16384 f16 (448 MiB / 1.75 GiB payload) vs recompute-prefill
wall — upstream claim is seconds vs minutes at 126k; local claim
must be measured, disk class labelled. · H: load+verify ≤2s @ctx4096
f16 warm cache [VM], ≥5× faster than re-prefill 4096; ids after
load == ids without save/load, bit-identical. · Gate: G-EXACT +
corruption tests (bitflip payload/header/token-ids, truncated file,
wrong model, wrong kv_mode, future version) all refuse cleanly.
· Kill: hash-verify cost >25% of load wall → offer `--trust` flag
design for Jo, default stays verified. · Est 4h [2–8h] · J · risk:
format becomes a compatibility promise — version field + refusal
semantics are the product; endianness/layout pinned in doc.
· Map: CPU-llms #11 (methods #9); no board row yet — new row.
Jo: **yes** — shipping a persistent format is a commitment.

### P6-15 — Save/load for q8tail + head-hybrid modes (format extension)
W3/P3 · dep: P6-05/P6-03 shipped flags, P6-14 v1 · files: format doc
append · steps: payload sections per region (q8 blocks + scales +
f16 tail; f32 head + f16 body), ageing state (which blocks already
quantized) persisted explicitly — reload must not re-quantize or
double-age; version bump v2, v1 loader refuses v2 cleanly.
· H: round-trip ids bit-identical to uninterrupted session in each
mode. · Gate: G-EXACT round-trip + boundary-ageing tests (save at
fed_len 127/128/255/256). · Kill: ageing state unrepresentable
without engine internals leak → save only at block boundaries,
document restriction. · Est 2h [1–4h] · J · risk: silent mode
confusion (q8tail file loaded as f16) — kv_mode in header + payload
length identity check both required. · Map: new row, gated.
Jo: no beyond P6-05/14 approvals.

### P6-16 — Cache repair after edits (approximate branch)
W3/P3 · dep: P6-11 + P6-14; Jo approx go-ahead · files: design
`docs/CACHE-REPAIR.md` first, candidate only if design survives ·
steps: (1) design: edit at position p invalidates KV ≥p exactly
(that's just P6-11 divergence — free, exact); repair is for the
harder case: keep suffix KV after an early edit, accepting stale
attention context (CPU-llms methods #9b, per-token attention notes
estimate which suffix positions actually attended to the edited
span; recompute only those + a refresh window); (2) prototype
offline on real-KV dumps: edit probes (replace token at p ∈
{10%, 50%, 90%} of ctx2048), measure KL vs exact-recompute for
repair policies {keep-all, recompute-top-k-attenders, refresh-last-128};
(3) only if offline KL passes, engine flag `--repair` with banner
saying approximate + mandatory refresh policy (full exact recompute
every N turns or on KL-proxy threshold). · H: keep-all KL_mean
>1e-2 for early edits (fails), top-k repair passes G-APPROX at
k ≤10% of suffix for mid/late edits, early edits always exact.
· Gate: G-APPROX vs exact recompute + adversarial edits (negation
flip, number change, name swap — semantic edits where stale KV is
most wrong). · Kill: offline KL fail at k=25% → close repair,
exact divergence (P6-11) is the answer; record as dead-end.
· Est 5h [3–10h] · J · risk: approximate-but-plausible wrong answers
with no visible signal — banner + per-turn repair report mandatory.
· Map: CPU-llms #11 (methods #9b); new row, gated. Jo: **yes,
gating** — approximate semantics in a session users trust as exact.

### P6-17 — Approximate-mode labelling + quality dashboard
W3/P2 · dep: first approx flag (P6-03/05/16) · files: `docs/KV-MODES.md`,
bench harness output · steps: single table of every KV mode
{f32 exact, f16 approx-small, f16head, q8tail, repair, sampled} ×
{bytes/token, gen_sha pin, KL_mean/max vs f32, ppl Δ, speed ctx1k/4k
paired, default/auto eligibility}; banner format uniform
(`kv=<mode> kv_exact=<bool> kv_bytes_token=<n>`); `--kv auto` may
only resolve to modes Jo whitelisted. · H: no mode ships without a
row; dashboard regenerates from evidence dirs, not hand-edited.
· Gate: doc + banner tests; stale-row check in CI (pin mismatch =
fail). · Kill: n/a. · Est 90m [45m–3h] · J · risk: dashboard becomes
marketing — every cell cites evidence dir + machine label or says
unmeasured. · Map: new row. Jo: **yes** — whitelist is Jo's.

### P6-18 — Long-ctx target definition packet (gate for W4)
W4/P0-of-W4 · dep: P6-02 curve · files: `docs/LONGCTX-TARGET.md` ·
steps: one-page decision packet for Jo: candidate targets
{ctx16k chat, ctx32k document, ctx128k corpus} × {RAM budget,
decode tok/s floor, exact vs approx allowed, machine (VM/phone/
Colab)} priced from P6-02 model + §1 tables (f16 32k = 3.5 GiB KV
alone; q8tail 1.8 GiB; sampled attention doesn't cut bytes).
No target stated ⇒ P6-19/20 do not start (CPU-llms #8 verdict).
· H: n/a (decision packet). · Gate: Jo picks target or declines.
· Kill: Jo declines → W4 closes, lane ends at W3. · Est 45m
[30–90m] · J · risk: building 128k machinery for a 4k product.
· Map: new row. Jo: **yes, the decision itself.**

### P6-19 — ctx16k/32k exact-attention viability (only if P6-18 target)
W4/P2 · dep: P6-18, P6-08, P6-05 · files: `archive/bench-longctx32k/` ·
steps: end-to-end pp32k+tg256 f16 vs q8tail on the target machine
class, wall/RSS/tok-s, attention share profile; ggml same-shape arm
only if lane 1 supplies it (labelled separately). · H: decode
attention ≥50% of step @32k f16; q8tail RSS fits target budget,
f16 doesn't (per §1). · Gate: G-BENCH on target hardware; quality
G-APPROX at 32k replay subset. · Kill: tok/s floor missed by >2×
in both modes → target infeasible exact, escalate to P6-20 or
re-scope with Jo. · Est 3h [1.5–6h] · Q · risk: multi-GiB runs on
shared VM — schedule idle/Colab, memory floor enforced. · Map:
new row gated. Jo: target only.

### P6-20 — Sampled attention (only if P6-18 states ctx≥32k + approx ok)
W4/P3 · dep: P6-18, P6-17 labelling · files: design first
`docs/SAMPLED-ATTENTION.md`, offline prototype before engine ·
steps: (1) offline on real-KV dumps ctx≥8k (generate dump via
long prompt; if dump infeasible, synthetic-KV with stated limits):
4-bit key halves sketch (7,168 B/token), sample ~547 positions
scaled to ctx (upstream 547/131k — re-derive sample count for
32k, don't copy), inverse-odds correction, heavy hitters exact
(top-mass positions always included), scrambled fixed randoms
(seed pinned, documented); (2) KL/loss vs exact attention across
prose/code/adversarial (needle-in-haystack retrieval, repeated
distractors, attention-sink stress, position-biased queries);
(3) engine flag only if offline passes. · H: KL_mean ≤2e-3,
needle retrieval ≥95% of exact at ctx32k, attention reads ≤10%
of exact; adversarial set is where it fails if anywhere.
· Gate: G-APPROX + needle/adversarial suite + upstream caveat
carried into docs verbatim in substance (loss +0.002 prose upstream,
adversarial text can defeat sampling). · Kill: needle <90% or
KL fail at 2× sample count → close, exact/q8tail is the long-ctx
story. · Est 8h [4–16h] · J · risk: silent retrieval failure —
worst failure mode in lane; banner + opt-in only, never auto.
· Map: CPU-llms #8; new row gated. Jo: **yes, gating.**

### P6-21 — KV for Qwen4/MoE + hybrid layers (design, no download)
W4/P2 · dep: lane owning Qwen4 shapes (s442/s443 gated downloads —
this lane does not download) · files: `docs/KV-QWEN4-DESIGN.md` ·
steps: parametrise §1 arithmetic by arch metadata {layers, nkv, d,
hybrid layer types}: full-attention layers get KV as today;
recurrent/DeltaNet-style layers (qwen4 #10 upstream) get fixed-size
state, not per-token KV — session/save-load must persist both,
prefix reuse applies to KV layers only, state layers need
checkpoint-at-position semantics (reuse only at exact checkpoint
boundaries — design the contract); MoE expert shelf (CPU-llms #10)
interacts via RAM budget: KV bytes vs expert cache bytes trade-off
table per ctx; FTZ/denormal in recurrent state = proof-contract
decision, flagged not taken. Synthetic-shape checksum harness
(CPU-llms #18 transfer) validates layout code before any real file.
· H: bytes/token formula predicts synthetic-shape RSS within 5%.
· Gate: design review + synthetic tests; no speed claims.
· Kill: arch metadata contradicts assumptions → revise doc, no code
to unwind. · Est 3h [1.5–6h] · J · risk: designing for a model that
may not land — keep it arithmetic + contracts, zero engine code.
· Map: s443-adjacent, s656 (MoE cache2) interface; new row.
Jo: no (download/promotion gates elsewhere).

### P6-22 — KV memory-budget auto (policy C revisit)
W4/P3 · dep: P6-04, larger model landed (s105–s115 class) · files:
`docs/KV-AUTO-THRESHOLD.md` append · steps: only if a second model
shape ships: byte-budget auto (f16 iff projected f32 KV > budget)
vs fixed-T; RAM probing makes runs machine-dependent (bad for bench
identity — original objection stands); design must include
`--kv auto` banner stating budget+resolved mode and a bench mode
that pins resolution. · H: fixed-T misprices by ≥2× bytes on the
new shape (else keep fixed-T). · Gate: G-EXACT boundary + identity
across machines with same budget. · Kill: one model shape only →
close, fixed-T stands. · Est 90m [45m–3h] · J · risk: machine-
dependent numerics surprise. · Map: extends s615. Jo: **yes.**

### P6-23 — Attention exactness audit (order/guard tier)
W2/P3 · dep: none · files: `docs/ATTENTION-EXACTNESS.md` ·
steps: document shipped attention accumulation order per path
(prefill pair-share, decode pairfused, `--attn w` scalar exact-order,
f16 read path), which are bit-equal to which, guard behaviour
(s623 tier0: empty ctx, ctx=1, cap boundary, inf/NaN K/V from f16
load s277), RoPE position edge at cap. · H: at least one path pair
claimed equal is only empirically equal — audit finds and pins it.
· Gate: doc + pin tests per path. · Kill: n/a. · Est 2h [1–4h] ·
J · risk: audit finds a live divergence — that's a find, escalate
to Jo same day, don't bury. · Map: **s623**. Jo: no.

### P6-24 — Dead-end registry maintenance for this lane
W0–W4/P3 · dep: each task's verdict · files: `docs/DEAD-ENDS.md`
append-only · steps: every kill above lands as a numbered entry
with evidence dir + reopen condition within the same PR as the
verdict; s613 slab closure and any q8tail/sampled/repair kill are
the expected entries. · H: n/a. · Gate: entry cites existing path,
numbers labelled. · Kill: n/a. · Est 15m per entry · J · risk:
registry drift (entries citing archived-away dirs — archive/ paths
are stable post-cleanup, use them). · Map: s431/s546 precedent.
Jo: no.

## 6. Jo decisions (approx-vs-exact is Jo's, collected)

1. **D1 (blocks W3):** may approximate KV modes (f16head, q8tail)
   ship as opt-in flags? May `auto` ever resolve to them? (P6-03/05/17)
2. **D2 (after P6-01/04):** auto T value; flip default f32→auto?
3. **D3 (blocks P6-11 promotion):** session API into shipped engine,
   API shape, growth policy v1.
4. **D4 (blocks P6-14 ship):** persistent KV save format commitment.
5. **D5 (blocks P6-16/20):** approximate session semantics (repair,
   sampled attention) acceptable at all, under what labelling?
6. **D6 (blocks W4):** stated long-ctx target (ctx/RAM/tok-s/machine)
   or explicitly none.
Defaults if Jo says "y — defaults": D1 opt-in yes, auto no; D2 keep
T=4096, default stays f32 until P6-01 + long-ctx quality spot-check;
D3 candidate yes, promotion after P6-13; D4 design yes, ship after
corruption suite; D5 offline prototypes only; D6 none until P6-02
curve exists.

## 7. Dedupe map (board rows → this plan, no double work)

s420→P6-01 · s567→P6-07 step 1 · s598→P6-08 · s606/s607/s616/s617/
s618/s623→P6-10 (+P6-23 for s623 audit half) · s610→P6-03 ·
s611→P6-05/06 · s612→P6-11/12/13 · s613→P6-07 (supersede or close) ·
s614→P6-02 · s615→P6-04/22 · s619→P6-09 · s422 done (spec for
P6-05) · s424 done (spec for P6-11) · s418 done (spec for P6-12) ·
s499 done (spec for P6-03) · s504 done (input to P6-04, contended —
do not re-price from it) · s656 MoE cache: interface only (P6-21),
owned elsewhere. New rows needed: P6-12, 14, 15, 16, 17, 18, 19,
20, 21, 24 (create only when their wave opens; queue rule: refill
meaningful rows, don't pad).

## 8. Sequence and honest expectations

First quiet window: P6-01 → P6-04 → D2. In parallel (no bench):
P6-11 candidate + P6-13, P6-14 design, P6-23 audit. Then D1/D3/D4
packet to Jo with measured numbers, not proposals. W2 kernels only
behind profile shares. W3 only behind D1. W4 only behind D6.
Expected lane outcome if all gates pass: cold pp/tg movement ≈
P6-07's pp512 component only (likely +0–2% prefill, 0% decode);
session wall 5–16× on repeated prefixes (exact); ctx4096 RAM
halved with speed verdict finally measured; ctx32k feasible at
1.8 GiB KV approximate or 3.5 GiB f16. Anyone quoting session or
long-ctx numbers as north-star pp/tg progress is mislabelling —
the dashboard (P6-17) exists to make that impossible.
