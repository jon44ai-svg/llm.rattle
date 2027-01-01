# engine-v20-residue (SHIPPED s687, promoted 2026-12-28 21:51 IST)

(Row claimed as s676, renumbered s678: s676/s677 were taken by
tu-micros, merged PR #355 while this ran; theirs kept.)

Combined residue candidate: prefilldiet s675 + decodeglue s674
merged onto then-shipped `engine-v20-vnni` (s416).
**Shipped s687** (Jon 2026-12-28 21:51 IST) after s648 speed
PASS [GH Actions t1] + s685 KL PASS (bitwise == v20);
rollback `engine-v20-vnni`. Attn default NOT flipped
(attn-exact 0.47x decode, s685). Foreign-C VNNI decode+prefill
TUs remain **UNPROVED** (oracle/gen_sha gates, not machine
proof); no proof weakened. Notebook synced s687 (rule 11).
Promotion record: `docs/PROMOTION-RESIDUE-S687.md`.

## Composition (disjoint merge, no new transform)

- Prefill half = `engine-v20-prefilldiet/` verbatim: quantize
  once token-major, share act buffers across Q/K/V and gate/up,
  bsums through the TU ABI (`vnni_prefill_matmat_bs`), ActsT
  round-trip deleted on the VNNI prefill path.
- Decode half = `engine-v20-decodeglue/` verbatim: Q8K-direct
  TU matvec (no alloc/copy/bsum-recompute), broadcast acts (no
  ab prep), fused greedy argmax under VNNI decode.
- `engine.rt`: clean 3-way merge (diet base + glue hunks, zero
  conflicts; hunks in disjoint regions). TU files byte-identical
  to their source candidates. Only renames: binary
  `engine_residue`, OUT default `/tmp/residue-combined`.
- Interaction surface: both halves read exact Q8K bsums
  (quantize_block invariant, unchanged); prefill writes shared
  token-major acts, decode reads Q8K acts in place — no shared
  mutable state between the halves. Identity gates below are
  the interaction test.

## Hypotheses

Written and committed before any build/bench run of this
combined candidate. Parent evidence: s675 paired pp128 median
1.0767x [VM t1 contended]; s674 paired decode median
1.1228/1.1590x contended but s673 profile prices glue+prep at
2.21% of decode step, so quiet decode effect ~1.02x.

- H1 identity [VM t1]: BIT-identical — check.py ALL PASS,
  pp128/gen128 gen_sha `6f9867799d6f` in all `--vnni` modes
  (off/auto/prefill/decode/all), f16 auto `4a9dee8c4031`,
  Paris every mode. Why: each half was bit-identical alone and
  the merge is disjoint; only data movement changes.
- H2 prefill [VM t1]: paired interleaved AB/BA pp128
  candidate/shipped-v20-auto median **1.05–1.10x** (quiet-
  expected; s675 measured 1.0767 contended, decode half does
  not touch prefill). Kill line: paired pp <1.02x ⇒ combined
  candidate fails its reason to exist; park, keep halves
  separate.
- H3 decode [VM t1]: paired decode median **1.00–1.05x**
  quiet-expected (s673 glue share 2.21% caps the honest
  effect; contended medians may print higher from alloc/cache
  pressure and are not quotable as magnitude). Kill line:
  paired decode <0.99x sustained ⇒ interaction regression,
  investigate before any packet.
- H4 no interaction regression: pp and decode ratios move
  independently (pp from diet only, decode from glue only);
  load/RSS no regression beyond noise.
- Load gate: loadavg >= 2 at bench time ⇒ paired interleaved
  ratios only, absolutes unquotable; serialize via bench flock
  (`/tmp/llm-rattle-quiet-bench.lock`) if present. Magnitude
  claims still owe a quiet/Actions run regardless.

## Promotion packet — gates still owed

This row does NOT promote. Before Jon could promote
`engine-v20-residue`, still owed:

1. Quiet/Actions fair suite (s648 design): paired interleaved
   vs shipped v20 (and ggml arm per fair-suite design) at
   loadavg1 <= 1.5 sustained or [GH Actions t1] slot — pp and
   decode magnitudes from contended [VM t1] runs are
   direction-only.
2. KL parity vs shipped v20 (logit-distribution gate, not
   just greedy gen_sha identity).
3. Notebook sync (rule 11): Colab worker owns `notebooks/`;
   engine-method change must land there before promotion.
4. Jon's explicit promotion decision (pointer flip only,
   rollback `engine-v20-vnni`).

## Hypotheses checked

Arms: candidate-auto vs shipped-`engine-v20-vnni`-auto,
pp128/gen128, taskset cpu3, gen_sha asserted every run,
serialized via bench flock. Two paired interleaved AB/BA
sessions x9 rounds [VM t1 contended]: session1 loadavg
4.90->0.93 (absolutes ~1/4 quiet: shipped med pp 18.14 /
dec 5.50 tok/s), session2 loadavg 1.02->2.43 (shipped med
pp 50.14 / dec 11.32). Absolutes unquotable; paired medians
direction-only. Full logs: results.txt.

- H1 identity: **held.** check.py ALL PASS [VM t1] —
  gen_sha `6f9867799d6f` all five --vnni modes
  (off/auto/prefill/decode/all), f16 auto `4a9dee8c4031`,
  Paris every mode, tensors=197. TU micro test_bsums.c
  bitwise 28/28 + adversarial 28/28. Build 1,094,960 B,
  same 3 simplify notes. No interaction break: the merged
  halves are bit-identical together, as alone.
- H2 prefill: **direction held, magnitude inconclusive.**
  Paired pp median session1 **1.2072x** (9/9 rounds >1.05,
  range 1.0591-1.7698), session2 **1.1127x** (7/9 >1,
  range 0.7025-2.5581), pooled 18 rounds **1.1662x**,
  16/18 >1.02. Above the 1.05-1.10 quiet-expected band —
  contended alloc/cache pressure plausibly amplifies the
  diet (s675 alone: 1.0767 contended); quiet magnitude
  still owed. Kill line (<1.02) not triggered.
- H3 decode: **inconclusive.** Paired decode median
  session1 **1.1898x** (7/9 >1), session2 **0.9737x**
  (4/9 >1), pooled **1.1563x**, 11/18 >1. Sessions
  straddle the 1.00-1.05 quiet-expected band; steal
  variance exceeds the s673-priced 2.21% glue share.
  Kill line (<0.99 sustained) not triggered — pooled and
  session1 are >1 — but no decode magnitude is claimed.
- H4 interaction: **held on identity, unproven on speed.**
  pp moved as diet-only predicts; decode did not regress
  in pooled median; load_s medians session1 13.20 vs
  15.56 favoured candidate, session2 6.55 vs 6.01 shipped
  (contended, record only).
- Verdict: combined candidate parked for Jon, NO
  promotion. Composition is exact and pp direction is
  consistent across 18 paired rounds; decode magnitude
  and quiet pp magnitude owe the gates above
  (quiet/Actions fair suite s648, KL parity, notebook
  sync to Colab worker).

## s880 adaptive PLD ported in (flag default off)

Port of s873 (pld-s873/, PASS code adapt/off 1.0457) into
shipped residue: `--pld on|off` default **off**; `--pld on`
= adaptive-k (first-token EWMA beta=.05 init .45, costs
[1,1.45,1.82,1.97], probe k1 every 16th opp, n=3 lookup,
k<=3) unless `--pld-k 1|2|3` pins fixed k (`adapt` explicit
also accepted). No default/promotion change (Jo's call).
Residue prefill chunk extracted verbatim as `forward_chunk`
(q8-KV/tiled/smallt paths preserved; PLD verify shares it,
t_count=m exact, rejected-draft KV overwritten next round).
Guards fail loud: greedy only, no --debug/--score/--tiled/
--attn online, vnni_pre_ok all layers+head, can_batch dims.

### Hypotheses (pre-registered before build/bench, s880)
Paired interleaved rotating off/k1/k2/k3/adapt ROUNDS=6,
code=lookup-s774/spike.py[:1200],
jsonl=.kanban/items.jsonl[:1200], gen128 greedy raw,
[VM t1 taskset -c 3], flock, ids equal all arms/round.
Gate: exactness hard; ship-flag PASS iff code adapt/off
paired median >=1.02 (s873 gate) — else CHECKPOINT note,
flag still default off, no promotion either way.
- H1 exact: ids off==k1==k2==k3==adapt==(--pld on default)
  code+jsonl; pp128/gen128 sha 6f9867799d6f all arms;
  Paris adapt; default-off sha unchanged (extraction is
  arithmetic-verbatim). adapt stats replicate s873 shape
  (code khist k1-dominant a_hat~0.57; jsonl k1->k3 ~0.89)
  modulo prompt drift (items.jsonl grew since s873).
- H2 code adapt/off [0.97,1.10] [VM t1]: s873 1.0457 on
  older base; residue decode/prefill deltas since (q8/tiled
  default-off, smallt default pad) should not move PLD
  verify economics materially.
- H3 jsonl adapt/off [1.45,1.85], adapt/k3 [0.90,1.0]:
  s873 1.7385/0.9662; jsonl head changed as board grew,
  alpha may shift either way.
- H4 m2/m1 [1.2,1.6], m4/m1 [1.8,2.2] [VM t1] (s873
  1.32/~2.0); if m2/m1>=1.8 adapt cannot win code.

### Results [VM t1 taskset -c 3, ROUNDS=6 rotating, flock]
check.py ALL PASS (all --vnni modes + f16 + PLD
off/adapt/default-on/k1/k3 sha 6f9867799d6f, Paris adapt).
Bench ids equal all arms every round, code+jsonl
(pld-s880-results.txt). Contended: loadavg 9.37 at start,
code rounds 4.2-8.5, jsonl 2.5-4.1; absolutes unquotable,
paired medians are the claim. Stats replicate s873
exactly (code adapt rounds=114 drafted=21 accepted=13
khist=15,21,0,0 a_hat=0.5730; jsonl 44/85/83
khist=0,11,0,25 a_hat=0.8938) — port is behaviour-identical.
- code: k1/off 1.0879, k2/off 0.9231, k3/off 0.9466,
  **adapt/off 1.0256 GATE >=1.02 PASS** (range
  1.0064-1.6739, all 6 rounds >1.0; round5 off arm hit
  contention dec 20.21 inflating every ratio that round —
  rounds0-4 adapt median 1.0142, so gate margin is thin
  and contention-dependent), adapt/k3 1.1113,
  adapt/bestfixed 0.9930.
- jsonl: k1/off 1.3434, k2/off 1.4641, k3/off 1.6488,
  adapt/off 1.6154, adapt/k3 0.9761.
- Verify costs: m2/m1 ~1.31-1.32, m4/m1 1.82 code /
  2.11 jsonl (last-round m_ms; contended).

### Hypotheses checked (s880)
- H1 exact/stats replication: HELD (sha all arms, ids
  equal, s873 stats byte-identical).
- H2 code adapt/off [0.97,1.10]: HELD 1.0256, gate pass
  (thin margin, see round5 caveat; quiet rerun advised
  before any default-on discussion — Jo's call).
- H3 jsonl adapt/off [1.45,1.85]=1.6154, adapt/k3
  [0.90,1.0]=0.9761: HELD.
- H4 m2/m1 [1.2,1.6]~1.32, m4/m1 [1.8,2.2]=1.82-2.11: HELD.
Verdict: PASS — adaptive PLD shipped in residue behind
`--pld` default off; no promotion/default change.
