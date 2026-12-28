# Lane 7 — Proofs / foreign-C exit / upstream Rattle (plan, 2026-12-28)

Planning only. Pin: llm.rattle `adbfb77`, Rattle compiler `01736db1`.
North star constraint: speed **without weakening proofs**; honesty labels
(proved / paper-proved / tested-not-proved / unproved-foreign) are
load-bearing — every task below states which label it earns, never more.
No upstream filing in this lane; no code changes in this lane.

## 0. Verified state at plan time (not assumed)

- Shipped `engine-v20-vnni`: unproved Rattle build + foreign-C VNNI TUs
  `vnni_decode.{c,h}` (209+39 lines) + `vnni_prefill.{c,h}` (257+44),
  oracle/ASan-tested, Jo-approved 2026-12-28, deletable when upstream
  lands. Engine hot path runs **no** proved asm (`vpmaddubsw` count 0,
  s121/s122): proved crates and shipped engine are currently disjoint.
- Proved crates 5/5 green in dispatch/schedule proved CI job:
  `q4k-asm` (maddubs), `q4k-block`, `q6k-block`, `matvec-proved`,
  `matvec-q6-proved` — plus, since the correction, **`vnni-dot-proved`**
  (6th proved target): `vpdpbusd` dot, single accumulator, 64 B/iter,
  contract len ≤65,536 exact i32 sum, adapted from bruce3401 (Apache-2.0,
  `LICENSE.bruce3401` in crate). Landed PRs #308–#311, proved dispatch
  52267020075 green [GH Actions] at pin — so pin-drift for *this* crate is
  already discharged; drift risk remains for any *new* ghost-import surface
  and for openrattle HEAD ≠ pin (proofs not checked there).
- s285 done: proved vnni_dot vs C twin [GH Actions t1, AMD EPYC 9V74]
  row256 0.665 / row1024 1.036 / row3072 0.989 / cache 1.004 / stream
  1.025; c4/c1 0.86–1.04 → 4-accumulator hypothesis **rejected at dot
  level on that machine** (single accumulator is not the bottleneck;
  latency chain hidden by OoO / stream-bound). This reprices s284's
  remainder (P7-03): unroll is now a proof-generality exercise, not a
  speed lever, unless re-measured in-engine shape.
- `crates/q8k-quantize`: extracted verbatim, unproved-CI-wired, 7 known
  vectors exact; deliberately absent from proved job (f32 spec blocker,
  upstream draft 06). s445 parked honestly — correct, keep parked.
- Board (last-row-wins): 570 done / 92 todo / 1 doing (s284) / 6 blocked.
  Lane-relevant open: s284 doing, s444 wire proved dots todo, s445 todo
  (parked), s620–s629 proved-refill todo, s38/s42/s175 blocked
  (s175 = execution-risk go-ahead, Jo's; s42 RMSNorm paper contract done
  as REF, machine proof blocked; s38 threading decision blocked).
- Upstream asks filed (VNNI, CPUID, mixed proved/unproved linking);
  drafts `docs/upstream/01–06` + FILING-PACKET; daily ~09:40 IST check,
  silent unless lands. Foreign code in program = **no verdict at pin** —
  the single fact that keeps proved kernels out of the shipped binary.
- Lemonbuds alignment (methods #12): same-bits-every-processor via ISA
  replacements, own sin/pow, order-pinned sums, one checksum all
  machines. This is exactly the checksum harness P7-24; it is also the
  *empirical* complement to proof: proof covers the kernel contract,
  checksum covers composition/dispatch/float order across machines.

## 1. Proof-coverage metric (define once, report every wave)

Two numbers, both computed from the shipped binary + a decode trace,
never from source-line counts (lines lie; hot bytes don't):

- **PC-hot (primary):** share of retired instructions in a fixed decode
  workload (pp1/tg128, greedy, shipped defaults, [machine+threads]
  labelled) whose executing body is covered by a machine-checked
  contract *in the shipped binary*. Today: **0%** — proved crates do not
  execute in `engine-v20-vnni`. Foreign-C VNNI share is reported
  separately as PC-foreign (tested-not-proved), portable-SIMD Rattle as
  PC-unproved. PC-hot + PC-foreign + PC-unproved = 100% of hot path.
- **PC-contract (secondary):** share of hot-path *producer obligations*
  discharged by proof vs assert vs paper vs nothing (AllQ8×BsumsOf,
  H hypothesis, softmax denom>0, RMSNorm ss finite, shape guards…).
  Today: 0 proved / P0 asserts in / paper for quantize+softmax+rmsnorm.
- Measurement: `perf record` + symbol attribution mapped to a checked-in
  `tools/proof_coverage_map.json` (symbol → label), regenerated per
  engine promotion; CI asserts labels sum and no symbol is unlabelled.
  Byte-share of `.text` is reported only as a sanity cross-check —
  instruction share is the claim.
- Reporting rule: any release note quoting "proved" must quote PC-hot
  next to it. A proved crate not linked into the binary contributes 0.

## 2. Milestones (exit criteria, not aspirations)

- **M-P0 Honest baseline (now):** PC-hot measured & published in repo;
  foreign TUs labelled everywhere; daily upstream check running.
- **M-P1 Proved dot = foreign dot:** proved VNNI form covers the exact
  shapes/layouts foreign TUs execute (unpack+scales included or
  explicitly excluded with price), bench-priced vs foreign [paired,
  labelled]; still not linked (verdict blocker) — readiness, not wiring.
- **M-P2 Producer chain closed on paper→assert→crate:** every producer
  obligation either proved, memcmp-gated, or P0-asserted; q8k crate
  proved *iff* f32 lemmas land (else stays extracted-unproved, labelled).
- **M-P3 Same-bits:** one checksum identical across ISA tiers
  (scalar/AVX2/AVX-VNNI/AVX512-VNNI), thread counts, and ≥2 machines;
  harness in CI; divergence = release blocker.
- **M-P4 Foreign exit (upstream-gated):** mixed-verdict linking (or
  proved CPUID+asm-in-unproved) lands upstream → one PR deletes both
  foreign TUs, PC-hot jumps to matvec share, gen_sha/checksum unchanged,
  speed delta priced paired. Until then M-P4 is a *prepared* PR, rehearsed.
- **M-P5 Tier-2 breadth:** tokenizer/loader/sampler/softmax/attention
  each at declared tier with cost/benefit on record; no tier claimed
  beyond its gate.

## 3. Proof tiers (vocabulary for P7-18…P7-23)

- **Tier 0 — guarded:** runtime asserts/guards + exact-oracle tests +
  fuzz where input is adversarial (loader). Label: tested-not-proved.
  Cost: hours. Buys: no silent wrong answer on checked conditions.
- **Tier 1 — specified:** written contract (requires/ensures, error
  bound) + paper proof or exhaustive/property harness in CI + memcmp
  gates for producers. Label: paper-proved / property-tested. Cost:
  days. Buys: obligation is stated precisely enough to machine-check
  later; regressions caught by harness, not by proof.
- **Tier 2 — machine-checked:** Rattle contract + proofs green in proved
  CI job, body is the executed body (or verdict-linked). Label: proved.
  Cost: days–weeks, often upstream-gated (f32 lemmas, mixed verdict).
  Buys: contract holds for all inputs in requires, no test-coverage gap.
- Rule: tier is per-component and per-claim (e.g. softmax denom>0 can be
  Tier 2 while exp monotonicity stays Tier 1 assumption A2). Never
  average tiers into a component label.

## 4. Task format & estimation basis

`P7-xx [wave/priority] title — dep; files; steps; H: hypothesis;
Gate: exact pass condition; Kill: stop condition; Est: median (p10–p90)
agent-min; Owner: role; Risk; Map: existing row; Jo?: decision flag.`
Estimates are agent-minutes for one focused agent incl. CI wait, from
lane history (proved-crate landings ~30–90m when surface exists;
upstream-gated items estimate only our side). Waves: W0 now/no-regret,
W1 readiness, W2 upstream-gated, W3 breadth. Priority P0>P1>P2 within wave.

---

## W0 — No-regret: measure, harden, keep honest (start immediately)

**P7-01 [W0/P0] PC-hot measurement + coverage map** — dep: none;
files: `tools/proof_coverage.py`, `tools/proof_coverage_map.json`,
`docs/PROOF-COVERAGE.md`, CI python job step; steps: perf-record decode
tg128 shipped defaults [VM t1 + GH runner], symbol→label map
(proved/foreign/unproved/libc), emit PC-hot/PC-foreign/PC-unproved +
producer-obligation table; H: matvec foreign share ≥50% of hot
instructions, PC-hot=0 exactly; Gate: map covers ≥99% sampled
instructions, unlabelled symbols fail CI, numbers reproduced ±2pp on
re-run; Kill: perf unavailable on both machines → fall back to
objdump byte-share + call-count model, label as estimate; Est: 60
(35–120); Owner: proof agent; Risk: inlining merges labels (mitigate:
`-fno-omit-frame-pointer` bench build, symbol-prefix rules); Map: new
(s507/s508 audits feed it); Jo?: no.

**P7-02 [W0/P0] Foreign-TU hardening audit (until exit)** — dep: none;
files: `engine-v20-vnni/vnni_{decode,prefill}.{c,h}`, `perf-vnni-decode/`
bench/oracle, `.github/workflows/ci.yml` vnni-asan job; steps: inventory
every entry point's argument contract (pointers, lens, alignment, scale
ranges, AllQ8 assumption), add boundary asserts in debug+ASan builds
only (zero release cost), confirm ASan+UBSan (`-fno-sanitize-recover=all`)
covers *both* TUs in CI (prefill joined — verify, don't assume), add
negative tests (len 0, misaligned, max-scale, q=−128 fence); H: no
reachable OOB/UB under contract inputs; Gate: ASan/UBSan exact-oracle
green both TUs, negative tests trap loudly, release gen_sha unchanged;
Kill: any UB found → fix is P0 pre-empting all W0; Est: 75 (40–150);
Owner: foreign-C agent; Risk: asserts accidentally in release hot path
(gate on NDEBUG, bench paired); Map: s416/s417 follow-through; Jo?: no.

**P7-03 [W0/P1] s284 finish-or-close decision package** — dep: s285
(done); files: `crates/vnni-dot-proved/`, `crates/q4k-asm/`, board s284;
steps: state finish criteria explicitly (below), price 4-acc proved
unroll as proof-generality vs speed (s285 rejected speed H at dot level
[GH t1]); either (a) do unroll as reusable multi-acc proof pattern for
P7-06, or (b) close s284 as "single-acc proved dot landed, unroll
rejected by s285" and split pattern work into P7-06; H: in-engine shape
(row3072, streaming) also shows c4/c1 ∈ [0.95,1.05]; Gate: s284 closed
or rescoped with written criteria: proved build green, contract
unchanged (exact sum, len bound), oracle exact, bench paired vs
single-acc labelled; Kill: proof rework >1 day for zero measured gain →
close with rejection note (dead-ends entry); Est: 30 decision (15–60),
+240 (120–480) if unroll executed; Owner: proof agent; Risk: sunk-cost
unroll; Map: s284 (doing); Jo?: **yes — close-vs-unroll is Jo's call**
(recommend close, fold pattern into P7-06 when shape demands it).

**P7-04 [W0/P1] Drift check: proofs vs openrattle HEAD** — dep: none;
files: `docs/UPSTREAM-DRIFT.md`, proved CI job (dispatch only); steps:
record pin vs upstream HEAD delta (commits touching asm/Mnemonics/
processor strings/logic), attempt proved build of all 6 targets against
HEAD in a throwaway dispatch (no pin change), classify failures
rename-drift vs semantic; H: HEAD still proves or fails only on renames
(as at pin: Rattle.dot ghost module, dot/try_dot names); Gate: written
drift verdict with exact failing targets/errors, pin unchanged; Kill:
HEAD unreachable/CI token scope → document and defer to daily check;
Est: 60 (30–150); Owner: upstream agent; Risk: none to shipped (read-only
+ dispatch); Map: new, feeds P7-25; Jo?: no (no filing, no pin bump).

**P7-05 [W0/P1] Exact-assert CI for q4k/q6k proved crates (s620/s621)**
— dep: P7-01 map optional; files: `crates/q4k-asm`, `crates/q6k-block`,
`tools/check_proved_ci.py`, ci.yml; steps: assert proved job target list
== crate list (no silent drop), contract strings unchanged vs golden,
oracle exact vectors run in unproved job; H: current CI already covers,
asserts pass unchanged; Gate: tamper test (remove target / weaken
requires) fails CI — negative-tested; Kill: none; Est: 45 (25–90);
Owner: CI agent; Risk: brittle goldens (hash contract block only);
Map: s620, s621, s507, s508; Jo?: no.

## W1 — Readiness: proved form covers what foreign executes

**P7-06 [W1/P0] Multi-accumulator proved VNNI form (shape-driven)** —
dep: P7-03 decision; files: `crates/vnni-dot-proved/src/lib.rt` (+proofs/
specs), `crates/vnni-bench/`; steps: generalise dot to N accumulators
(N=2,4) over interleaved 64 B strides with exact-sum contract identical
to single-acc (associativity of i32 addition under no-overflow bound —
prove bound first: |sum| ≤ 255·128·len, len cap keeps ≪2^31), bench
paired vs single-acc at engine shapes (row 1024/3072/8192, cache+stream)
[GH t1 + VM t1, never cross-compared]; H: multi-acc ≤1.03× single-acc
everywhere (s285 prior) — value is pattern reuse for prefill tiles, not
decode speed; Gate: proved build green all variants, oracle exact incl.
len edges (0,63,64,65,65536), bench table labelled; Kill: proof of
reassociation needs new axioms/holes → stop, single-acc stands; Est: 300
(150–600); Owner: proof agent; Risk: proof blow-up in generated names
(keep fn names stable, cf. s284 rename lesson); Map: s284 remainder;
Jo?: no, unless gate fails and axiom is proposed (then yes, default no).

**P7-07 [W1/P0] Nibble-unpack + scales proof obligations (Q4_K)** —
dep: P7-06 optional; files: new `crates/q4k-vnni-proved/` (or extend
q4k-block), `docs/PRODUCER-OBLIGATIONS.md`; steps: state obligations
separately — (a) unpack: u4 nibble → u8 lane exact, shuffle/permute
indices are a permutation (no lane duplicated/dropped), (b) subblock
scale/min application: integer S/M exact, f32 epilogue (d/dmin f16→f32,
accumulation order) explicitly Tier 1 until f32 lemmas, (c) bsums
correction term exact; implement proved asm for (a)+(c) if Mnemonics
surface allows (vpshufb/vpand/vpsrlw ghost-import check first, cf.
Avx512 precedent), else Tier 1 spec + exhaustive lane test; H: unpack
provable with existing mnemonic surface; Gate: proved build green or
written surface-gap with exact missing mnemonic (→ upstream ask delta,
P7-26), oracle exact vs foreign TU on random+edge blocks; Kill: surface
gap + no workaround in 1 day → Tier 1, record, move on; Est: 360
(180–720); Owner: proof agent; Risk: shuffle semantics in logic model
may lag codegen (drift check P7-04 first); Map: s444 prerequisite,
s173 repack equivalence; Jo?: no.

**P7-08 [W1/P0] Q6_K proved VNNI shape** — dep: P7-07 pattern; files:
`crates/q6k-block/`, new proved variant; steps: Q6 unpack (6-bit fields
across ql/qh) obligation statement, 16-wide subblock half-pad problem
(UPSTREAM-ASKS #3: new kernel shape needed, s32 territory) — design
32-wide form or paired-subblock form, prove exact S/M; H: paired form
avoids half-pad waste ≤5% vs foreign; Gate: proved green + oracle exact
+ paired bench vs foreign Q6 path labelled; Kill: shape forces layout
change in repack → escalate (layout is cross-lane); Est: 360 (180–720);
Owner: proof agent; Risk: Q6 proof historically heaviest; Map: s444,
s122; Jo?: only if layout change proposed.

**P7-09 [W1/P1] Price proved form vs foreign (speed cost of proof)** —
dep: P7-06/07/08 shapes exist; files: `crates/vnni-bench/`,
`docs/PROVED-VS-FOREIGN.md`; steps: paired same-session bench proved
kernel vs foreign TU at decode matvec + prefill matmat shapes, cache +
stream, [VM t1] and [GH t1] separately; include boundary-check cost
(runtime requires checks: AllQ8 scan is O(n) — price it, likely
assert-in-debug-only + producer proof instead); H: proved within
0.97–1.03× foreign (same instruction, same layout); Gate: table with
paired ratios + instruction counts (vpdpbusd count equal), verdict
"proof is free / costs X%"; Kill: proved >5% slower → root-cause
(alignment? accumulator? unpack) before any wiring talk; Est: 90
(45–180); Owner: bench agent; Risk: contended absolutes quoted (ratios
only, labelled); Map: s285 extension; Jo?: no.

**P7-10 [W1/P1] CPUID/dispatch proof story** — dep: none (design);
files: `docs/DISPATCH-PROOF.md`, `archive/perf-dispatch-integrate/`
reference; steps: specify what is provable vs trusted — CPUID itself is
a hardware fact (trusted oracle, like asm semantics), dispatch *logic*
(ladder: CPUID+XCR0 → rung, never select rung above detected features)
is a pure function: Tier 2 candidate as proved crate over synthetic
feature vectors; autotune/trust-gate stays Tier 0 (measured, kill-switch
`RATTLE_DISPATCH=scalar`); same-bits obligation: every rung exact-equal
integer result (P7-24 checksum enforces empirically); H: ladder logic
extractable without OS surface; Gate: spec + synthetic-machine test
matrix exhaustive over feature subsets, no rung selectable without its
features; Kill: extraction needs foreign CPUID in proved program (kills
verdict) → keep Tier 1 spec, upstream CPUID ask carries it; Est: 120
(60–240); Owner: proof+dispatch agent; Risk: proving the wrong layer
(autotune is policy, not theorem); Map: s133, s417; Jo?: no.

**P7-11 [W1/P0] Mixed-verdict exit ramp: rehearsed one-PR foreign
deletion** — dep: P7-07/08/09 (proved shapes ready), upstream landing
for execution; files: rehearsal branch spec `docs/FOREIGN-EXIT.md`,
`engine-v20-vnni/` successor dir; steps: write the exact PR checklist
now, rehearse everything rehearsable without upstream (proved kernels
linked into a *proved* harness binary, oracle/checksum vs shipped):
1) upstream feature identified (mixed-verdict linking / asm-in-unproved
/ CPUID+VNNI surface) + pin bump PR separate, proofs re-green at new pin;
2) swap foreign calls → proved crate calls behind same internal API;
3) delete `vnni_decode.{c,h}` + `vnni_prefill.{c,h}` + build glue +
ASan job retarget; 4) boundary requires: discharged by producer proof
or debug asserts, stated per call site; 5) gen_sha + same-bits checksum
identical, Paris/greedy diff empty; 6) paired bench vs foreign build
[VM t1] + [GH t1], regression >2% blocks; 7) PC-hot recomputed (P7-01),
release wording updated, foreign labels removed only where earned;
8) rollback = revert PR (foreign TUs return bit-identically);
H: swap is mechanical because API was kept identical (verify now);
Gate (rehearsal): checklist + harness binary exact vs shipped on oracle
corpus; Gate (real): all 8 steps green in one PR; Kill: upstream form
forces layout/API change → re-plan as migration, not deletion;
Est: 120 rehearsal (60–240), 180 execution (90–360) post-landing;
Owner: integration agent; Risk: pin bump breaks unrelated proofs
(separate PR, P7-04 drift data); Map: s444, upstream 03/04; Jo?: **yes
at execution** (pin bump + promotion), no for rehearsal.

**P7-12 [W1/P1] Wire proved Q4/Q6 dots — interim options priced
(s444)** — dep: P7-09, P7-11; files: `docs/PROVED-VS-FOREIGN.md` §s444;
steps: enumerate interim routes honestly: (a) wait for mixed verdict
(PC-hot stays 0, speed kept), (b) `--unproved`+asm opt-in if upstream
lands #4 (executes proved *body*, no theorem cover — label
"proved-body, unproved-program"), (c) foreign body behind proved
contract (status quo, label foreign), (d) whole-engine proved build
(infeasible: 6.5k-line crate, no contracts — cost it once, reject on
record); price each in speed/PC-hot/trust; H: (b) is strictly better
than (c) at equal speed; Gate: decision table Jo can act on when any
upstream piece lands; Kill: none; Est: 45 (25–90); Owner: proof agent;
Risk: label creep ("proved engine") — wording templates included;
Map: s444; Jo?: **yes when choosing**, no for pricing.

**P7-13 [W1/P1] q8k-quantize crate: unblock path (s445/s622)** — dep:
upstream f32 lemmas (draft 06) for Tier 2; files: `crates/q8k-quantize/`
(extracted, unproved-wired), `proof-f32/`, `proof-q8quant/`; steps:
(a) now: keep extraction bit-identical gate + harness in CI, add
Tier 1 contract file (requires H, ensures AllQ8×BsumsOf) as spec of
record; (b) probe: search pin tree for any usable f32 spec surface
(rounding/to_bits/order) — re-run s445 H1 check at each pin bump;
(c) on lemmas landing: machine-check in dependency order (nearest_int →
product bound |p|<127.5 → max-loop invariant → bsums), move crate into
proved job, `check_proved_ci.py` updated same PR; H: mechanical once
lemmas exist (s174 paper proof is the script); Gate: proved build green
with real ensures (vacuous/`#[unconfined]` green = fail), 7 vectors +
property harness exact; Kill: lemmas land partial (e.g. no exp) →
prove quantize subset, softmax stays conditional, say so; Est: 60 now
(30–120), 480 post-lemmas (240–960); Owner: proof agent; Risk: local
float model drifting from codegen — forbidden route, on record;
Map: s445, s622, s509, s627; Jo?: no (filing 06 already Jo-gated).

**P7-14 [W1/P1] RMSNorm unblock path (s42/s175)** — dep: Jo go-ahead
for s175 execution-risk; files: `proof-rmsnorm/`, `kernels/ref/`
CONTRACTS, engine norm sites; steps: (a) Tier 0 done-ish: ss-finite
asserts (P0 guards) verify in shipped engine; (b) Tier 1: merge paper
contract (error bound γ_n/2+6u) + 407-case harness as spec of record,
state residual-magnitude invariant as the missing lemma (only route to
discharging ss-finiteness by proof, PRODUCER-OBLIGATIONS P1.5);
(c) Tier 2: standalone proved kernel + engine refactor to call it
(inlined sites not covered), needs f32-slice spec harness — same
blocker family as P7-13; H: Tier 1 mergeable without new risk once Jo
clears s175; Gate: harness green in CI (already), contract doc merged,
asserts verified in shipped binary; Kill: invariant unstateable →
asserts are the honest discharge, permanently labelled; Est: 90 Tier 1
(45–180), Tier 2 gated/480+; Owner: proof agent; Risk: executing
unmerged s175 work without go-ahead — do not; Map: s42, s175, s330;
Jo?: **yes — s175 go-ahead is the blocker.**

**P7-15 [W1/P2] i16 bounds crate (s628) + quantize producer assert
(s627)** — dep: none; files: `crates/` new small crate or q6k-block
extension, `tools/check_producers.py`; steps: machine-check i16
intermediate bounds (maddubs saturation stage, q=−128 fence 32768 case)
as standalone lemma crate reusable by Q4/Q6/VNNI contracts; producer
assert: every Q8K producer memcmp-gated or asserting AllQ8 at boundary
in debug; H: bounds lemma already implicit in proved crates — extraction
is refactor, not new proof; Gate: proved green, existing crates
unchanged contracts, tamper test on producer gate; Kill: extraction
forces contract edits → keep inline, document; Est: 150 (75–300);
Owner: proof agent; Risk: low; Map: s627, s628, s588 fence; Jo?: no.

**P7-16 [W1/P1] Proof CI speed/cache** — dep: none; files:
`.github/workflows/ci.yml` proved job, `tools/check_proved_ci.py`;
steps: measure proved job wall time cold/warm [GH Actions], cache Bazel
output + compiler download keyed on pin+c crate hashes, keep
dispatch/schedule-only gating (never per-push until warm <10m), add
per-target timing to job summary, Colab cache re-export (s177) only if
still used; H: cache hit cuts ≥50% warm time; Gate: two consecutive
dispatch runs, second ≥50% faster, all 6+ targets green, cache key
invalidates on pin/crate change (tamper test); Kill: cache correctness
doubt (stale proof artifacts) → no cache, speed is not worth a false
green; Est: 90 (45–180); Owner: CI agent; Risk: **false-green via stale
cache — highest-severity CI risk in lane**; mitigate content-hash keys +
periodic cold run weekly; Map: s177, s343; Jo?: no.

**P7-17 [W1/P2] Foreign-C fuzzing beyond oracle** — dep: P7-02; files:
`perf-vnni-decode/` fuzz harness, ci.yml vnni-asan; steps: libFuzzer/
AFL-style harness over both TUs' entry points with contract-valid input
generator (valid shapes/scales, adversarial values), ASan+UBSan, corpus
checked in, CI time-boxed 120s + weekly longer; differential vs scalar
oracle on every input; H: no crash/mismatch in 10^7 cases; Gate: corpus
+ harness in CI, seeded crash (tamper) caught; Kill: generator can't
express valid layout → structured random oracle tests instead, labelled;
Est: 120 (60–240); Owner: foreign-C agent; Risk: fuzzing invalid inputs
proves nothing about contract — generator validity is the work;
Map: new, extends s416 gates; Jo?: no.

## W3 — Breadth: component tiers (tokenizer/loader/sampler/softmax/attention)

Cost/benefit frame for all five: these are not hot-path instruction
share (matvec is), so Tier 2 here buys *correctness breadth*, not
PC-hot. Sequence by silent-wrong-answer risk × adversarial input:
loader > softmax/attention guards > sampler > tokenizer. Tier 0/1 for
all is cheap insurance; Tier 2 only where contract is integer/pure.

**P7-18 [W3/P1] Loader/GGUF: Tier 0→1 (s625)** — dep: none; files:
engine loader, `docs/` loader spec, fuzz corpus; steps: Tier 0: strict
header/metadata validation (eps>0, shape guards rows%64/32 cols%256 at
load, duplicate/overlap rejects — six-flip probe set as regression),
fuzz expand (s528); Tier 1: written spec of accepted GGUF subset +
reject table, property harness (mutated headers never crash, always
reject-or-load-exact); Tier 2: not proposed (parser proof cost ≫ benefit
while format evolves; revisit if loader freezes); H: all malformed
inputs reject loudly, none silently misload; Gate: fuzz corpus green
ASan, reject table exact; Kill: spec drift vs ggml — spec is *our*
subset, label as such; Est: 180 (90–360); Owner: loader agent; Risk:
over-strict rejects break real models (golden model set gate);
Map: s625, s512, s528; Jo?: no.

**P7-19 [W3/P1] Softmax + attention guards: Tier 0→1, denom crate
(s623/s629)** — dep: f32 lemmas for Tier 2; files: `proof-softmax/`
(1054 cases, libm-expf mirror), engine attention; steps: Tier 0:
denom>0∧¬NaN assert per head, mx init fix vs −1e6 sentinel; Tier 1:
paper contract (order preservation conditional on exp monotonicity A2 —
label conditional), harness in CI (done s363); Tier 2 candidate:
denominator-positivity crate *only* (integer/f32-order lemma subset),
full softmax Tier 2 blocked on exp lemma; attention: score/KV
finiteness guards (kv16_load inf/NaN owed), online-softmax equivalence
Tier 1 (reassociation changes bits — same-bits P7-24 decides);
H: guards catch sentinel-underflow class; Gate: harness + guard
negative tests green, A2 labelled wherever order claimed; Kill: exp
lemma never lands → Tier 1 permanent, honest; Est: 120 (60–240) Tier 0/1,
+300 denom crate; Owner: proof agent; Risk: libm expf ≠ Rattle exp —
mirror assumption stated; Map: s623, s629, s510; Jo?: no.

**P7-20 [W3/P2] Sampler/top-k: Tier 1 spec (s626)** — dep: none;
files: `docs/` sampler spec, seeded harness; steps: Tier 0: temp NaN
reject (done P0), top-k/top-p boundary asserts; Tier 1: spec —
deterministic given (logits, seed, params), tie-breaking order pinned,
top-k exact set property vs brute force on random logits, seeded golden
sequences; Tier 2: top-k selection is integer/comparison-pure —
feasible proved crate if spec freezes, but benefit low (sampler bugs
are loud, not silent-corrupt); H: tie order is the only nondeterminism
source; Gate: property harness exact incl. ties/NaN-logit policy stated;
Kill: params still evolving → spec versioned, no crate; Est: 90 (45–180);
Owner: sampler agent; Risk: RNG spec coupling; Map: s626, s513;
Jo?: no.

**P7-21 [W3/P2] Tokenizer/BPE: Tier 1 spec (s624)** — dep: none;
files: `docs/` tokenizer spec, golden corpus; steps: Tier 0: byte-fallback
+ added-token audits (s532/s533), golden encode/decode round-trip;
Tier 1: merge-order spec (rank table is data — spec = algorithm +
table hash), property: decode∘encode = identity on byte strings,
merge determinism; Tier 2: not proposed (string-heavy, table-driven;
proof cost high, bugs loud via golden diff vs ggml); H: round-trip +
golden parity vs reference tokenizer on corpus; Gate: corpus exact,
table hash pinned in CI; Kill: chat-template scope creep — templates
are Tier 0 golden only; Est: 120 (60–240); Owner: tokenizer agent;
Risk: vocab updates invalidate goldens (hash gate makes it loud);
Map: s624, s511; Jo?: no.

**P7-22 [W3/P2] Threading decision proof impact (s38)** — dep: P7-01;
files: `docs/` threading note, matvec-proved; steps: state proof
consequence of each threading option: row-partitioned matvec preserves
exact integer sum (disjoint rows, no reduction reassociation) → proved
contract survives; split-K/reduction threading reassociates f32 epilogue
→ bits change, same-bits checksum must re-pin, Tier 1 order spec needed;
H: row-partition is proof-free; Gate: decision doc with PC-hot/bits
impact per option; Kill: none; Est: 45 (25–90); Owner: proof agent;
Risk: perf lane chooses split-K for speed — then checksum re-pin is
Jo-visible; Map: s38 blocked; Jo?: **yes — threading choice itself.**

**P7-23 [W3/P2] Repack equivalence Tier 1→2 (s173)** — dep: P7-07;
files: `proof-repack/` harness, converter; steps: L1–L4 converter+kernel
equivalence: Tier 1 harness exhaustive components (done), Tier 2 needs
Simd<T,32> lane spec or asm reference body + injectivity lemmas +
write-order invariant (parallel converter invalidates L1(c) — re-prove
if load parallelizes, cross-lane flag); H: sequential converter
provable once lane spec exists; Gate: spec + harness green, parallel-load
change blocked on re-proof note in CLAUDE rules; Kill: lane spec absent
upstream → Tier 1 permanent; Est: 240 (120–480); Owner: proof agent;
Risk: silent invalidation by parallel load (guard: check_producers +
checksum); Map: s173; Jo?: no.

## W1/W2 — Same-bits, upstream maintenance, licence

**P7-24 [W1/P0] Same-bits checksum harness (Lemonbuds #12)** — dep:
P7-10 spec; files: `tools/check_same_bits.py`, CI jobs, `docs/SAME-BITS.md`;
steps: fixed prompt set → greedy N tokens + logits checksum (hash of
f32 bits at pinned positions) + integer S/M checksum per layer sample;
run matrix: ISA tiers forced (scalar/AVX2/AVX-VNNI-256/AVX512-VNNI-512
via `RATTLE_DISPATCH=`), threads t1/t2/t4, machines [VM, GH runner,
Colab/DO when available — each labelled, checksum must match across
*all*]; order-pinned sums: any reduction order change is a checksum
change requiring explicit re-pin commit; own sin/pow audit: list every
libm call in hot path (exp, sqrt/rsqrt, pow) — each is a same-bits risk
across libm versions, replace or pin (Lemonbuds practice) as follow-ups
priced separately; H: integer paths already bit-identical all tiers,
f32 epilogue identical given pinned order + same libm; Gate: harness in
CI, tamper (flip one scale bit / force wrong rung) fails, checksum
published per release; Kill: f32 epilogue diverges across tiers →
localise to epilogue order/libm, do not weaken checksum to tolerance
(that would abandon same-bits); Est: 180 (90–360); Owner: correctness
agent; Risk: checksum brittleness blocking legit speed work — re-pin
process is one reviewed commit with reason, not a waiver; Map: new
(s278 dispatch gate is precursor); Jo?: re-pin policy yes/no (recommend:
re-pin allowed, silent drift never).

**P7-25 [W0/P0, recurring] Upstream ask maintenance + daily check** —
dep: none; files: `docs/upstream/` 01–06, FILING-PACKET, daily ~09:40
IST check job; steps: daily check stays silent-unless-lands (VNNI/CPUID/
mixed-verdict surface in openrattle HEAD: mnemonic table, processor
strings, verdict/linking docs, release notes); weekly: re-verify filed
issues still accurate vs HEAD (evidence pins, bench labels [VM t1],
no contended absolutes), update FILING-PACKET record table; response
playbook: (a) maintainer asks repro → minimal crate + exact error
(`no verdict… needs '--unproved'` class) within 1 day, pin stated;
(b) design counter-proposal → evaluate against P7-11 checklist, Jo
decides trust-label changes; (c) PR invited → smallest landable slice
first (cast/bitcast 01, f32 lemma subset 06), our proofs as tests,
telemetry/licence check before contributing; (d) landed → P7-04 drift
+ P7-11 execution path, pin bump separate PR; (e) declined/deferred →
#4 opt-in fallback ask, foreign hardening (P7-02/17) becomes long-term;
H: silent check catches landing ≤24h; Gate: check log + packet current,
zero stale claims in filed issues; Kill: check noise → tighten to
surface-diff only (proactivity-off rule); Est: 15/week steady (10–30),
120 per maintainer response (60–300); Owner: upstream agent; Risk:
filing/commenting beyond Jo approval — restricted connector allowlist
is the fence, no filing in this lane; Map: s186/s212/s271/s338;
Jo?: **yes for any new filing/PR/trust-label change**, no for monitoring.

**P7-26 [W1/P2] Upstream ask deltas from proof work** — dep: P7-07/08
surface gaps; files: `docs/upstream/` new drafts only; steps: each
missing mnemonic/lane-spec/f32-lemma found by W1 becomes a draft delta
(exact instruction, semantics needed, minimal example, workaround cost)
appended to packet, *not filed* without Jo; H: gaps are few and named;
Gate: draft per gap with repro; Kill: gap has cheap workaround → no ask;
Est: 45 each (25–90); Owner: upstream agent; Risk: ask inflation —
P1-small discipline (01/06 pattern); Map: upstream 01–06; Jo?: **yes to file.**

**P7-27 [W0/P1] Licence/NOTICE hygiene (Lemonbuds + bruce3401)** — dep:
none; files: repo `LICENSE`/`NOTICE` (create if absent), crate licences;
steps: inventory third-party-derived code already in tree
(`vnni-dot-proved` Apache-2.0 bruce3401 — licence file present, verify
attribution in README + NOTICE entry); Lemonbuds: **inspiration only so
far** (methods, not code) — if any code ever ports: record source repo +
commit + licence *before* porting, check compatibility with repo licence,
preserve notices, mark derived files, secret/licence scan in CI; no
porting from HF model-card weights/code without licence read; H: current
tree clean except bruce3401 handled; Gate: NOTICE complete, scan step
green, tamper (unattributed copied file) flagged by review checklist;
Kill: incompatible licence → reimplement from spec (clean-room note) or
drop; Est: 60 (30–120); Owner: docs agent; Risk: silent copy-paste in
speed lanes — checklist in PR template; Map: new; Jo?: only if licence
forces reimplementation scope.

**P7-28 [W2/P1] Post-landing proof expansion (only if mixed verdict
lands)** — dep: P7-11 executed; files: engine successor, crates/;
steps: extend proved linking beyond matvec in PC-hot order (quantize if
P7-13 done, RMSNorm/softmax Tier 2 if lemmas landed), PC-hot target
≥80% hot instructions, remaining unproved labelled; H: linking cost per
kernel is mechanical after first; Gate: PC-hot measured per kernel,
checksum unchanged each step; Kill: per-kernel linking friction >1 day
→ stop at matvec, reassess; Est: 180/kernel (90–360); Owner: proof
agent; Risk: scope creep into whole-engine proof (rejected P7-12d);
Map: s444 successor; Jo?: promotion yes.

## Sequencing & totals

- **Immediate (W0):** P7-01, 02, 04, 05, 25, 27 + P7-03 decision.
  ~6–7 agent-hours, no Jo blocker except s284 close-vs-unroll.
- **Readiness (W1):** P7-24 first (protects everything), then 07→08→09,
  06 if shape demands, 10, 11 rehearsal, 12, 13a, 14 Tier 1 (Jo s175),
  15, 16, 17. ~35–45 agent-hours median; parallelisable across
  proof/CI/foreign agents (files disjoint except ci.yml — serialise
  CI edits).
- **Breadth (W3):** P7-18, 19, then 20, 21, 22, 23 as filler between
  upstream waits. ~15 agent-hours.
- **Upstream-gated (W2):** P7-11 execution, 13 Tier 2, 14 Tier 2, 28 —
  prepared, not started; daily check (P7-25) is the trigger.
- **Jo decisions queued:** s284 close vs unroll (P7-03, recommend close);
  s175 go-ahead (P7-14); same-bits re-pin policy (P7-24, recommend
  explicit re-pin); threading (P7-22); any filing/PR (P7-25/26);
  pin bump + foreign-exit promotion when upstream lands (P7-11).
- **Success definition for the lane:** PC-hot measured and rising only
  via executed proved bodies, foreign TUs hardened and deletable in one
  rehearsed PR, same-bits checksum gating every release, and no label
  anywhere claiming more than its gate earned.

## Appendix A — Hypothesis ledger (pre-registered, check on completion)

| # | Hypothesis | Source task | Falsifier |
|---|---|---|---|
| H1 | PC-hot today = 0%, foreign matvec ≥50% hot instr | P7-01 | any proved symbol sampled in shipped binary |
| H2 | No reachable UB in foreign TUs under contract | P7-02/17 | ASan/UBSan/fuzz hit on valid input |
| H3 | 4-acc proved dot ≤1.03× single-acc, all shapes | P7-03/06 | paired ratio >1.03 cache or stream |
| H4 | Unpack provable with pin mnemonic surface | P7-07 | missing shuffle/permute semantics in logic |
| H5 | Proved form within 0.97–1.03× foreign, equal vpdpbusd count | P7-09 | >5% gap → layout/alignment root cause |
| H6 | Dispatch ladder extractable as pure proved function | P7-10 | needs foreign CPUID inside proved program |
| H7 | Foreign exit is mechanical swap (API identical) | P7-11 | rehearsal harness mismatch vs shipped |
| H8 | q8k machine-check mechanical once f32 lemmas land | P7-13 | lemma set insufficient for nearest_int bound |
| H9 | Integer paths bit-identical all ISA tiers/threads | P7-24 | checksum divergence localised to integer S/M |
| H10 | Warm proved CI ≥50% faster with content-hash cache | P7-16 | cache hit without speedup, or stale-green risk |

Each completed task appends held/rejected + evidence link to its board
row (CLAUDE rule 12); rejected H3/H5 reprices P7-06/09 successors, H9
rejection blocks release until localised — never tolerance-waived.

## Appendix B — Label wording templates (copy verbatim, no improvisation)

- Shipped today: "engine-v20-vnni: unproved Rattle build; VNNI matvec/
  matmat in foreign C, oracle/ASan-tested, not proved; proved crates
  (q4k/q6k/matvec/vnni-dot) are CI-verified but do not execute in the
  shipped binary (PC-hot 0%)."
- After `--unproved`+asm opt-in (if lands): "proved kernel bodies execute
  in an unproved program; contracts are not theorem-checked at call
  sites; PC-hot counts body coverage only, labelled as such."
- After mixed-verdict exit: "matvec/matmat kernels machine-checked and
  verdict-linked (PC-hot X%); remaining engine unproved; producer
  obligations: [proved/asserted/paper list]."
- Forbidden at every stage: "proved engine", "verified inference",
  quoting a proved-crate bench as shipped-engine speed, or a harness/
  paper result as machine-checked.
