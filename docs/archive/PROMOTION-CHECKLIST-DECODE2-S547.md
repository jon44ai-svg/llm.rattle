# Promotion checklist — engine-v19-kvauto-decode2 (s547)

Docs-only checklist for Jon's promotion decision. Candidate:
`engine-v19-kvauto-decode2/` (s413/s414 Q4 slice-hoist/u8 + Q6
slice-hoist/k-unroll4 on shipped `engine-v19-kvauto`, s428 B+).
**Nothing here promotes anything.** Shipped stays
`engine-v19-kvauto` (default `--kv f32`, `--kv auto` opt-in
T=4096) until Jon says promote. This file is the decode2
successor to `docs/PROMOTION-CHECKLIST.md` /
`docs/PROMOTION-EXECUTION.md` (kvauto round, now historical);
it does not edit them. Evidence: `archive/bench-decode2/` (s457),
`engine-v19-kvauto-decode2/{README.md,gates.txt,transform.py}`,
`STATUS.md` 2026-12-28 01:35 IST.

## Hypotheses

Written before the s547 verification pass below (CLAUDE rule
12). This row is a docs audit, not a new bench: no engine is
run, so every speed number cited keeps its original
machine/thread label and no new speed claim is made.

- H1 identity pins present [VM t1, recorded]: candidate
  `gates.txt` ends ALL PASS with f32/auto gen_sha
  `6f9867799d6f`, f16 `4a9dee8c4031`, kv-auto boundary
  cap4095 f32 / cap4096+ f16, score auto == f32. Why:
  kernel-only transform, per-accumulator order unchanged
  (`transform.py` docstring), so pins must match shipped.
- H2 bench arithmetic reproduces [VM t1, recorded]:
  recomputing `archive/bench-decode2/results.json` gives paired
  medians pp 0.9825 / decode 1.0639, all 5 decode pairs
  > 1.04, pp pairs straddling with one low outlier
  (~0.91). Why: `summary.txt` was generated from the same
  JSON; a mismatch would mean the headline is not quotable.
- H3 tradeoff is net-positive at pp128/gen128 [VM t1,
  derived]: total time from the recorded medians improves
  ~3% despite pp −1.8%, and break-even is well under
  1 gen token per prompt token. Why: decode is ~2/3 of
  wall time at equal pp/gen counts (31.90 vs 67.80 tok/s
  shipped), so +6.4% decode outweighs −1.8% pp.
- H4 promotion surface is pointer-flip only: every shipped
  pointer (README, notebook `ENGINE_DIR`, CI build dir,
  `tools/check_promotion_prep.py`, `docs/INDEX.md`,
  `STATUS.md`) still names `engine-v19-kvauto`, candidate
  spec already exists in the notebook, and no format/layout
  change is involved. Why: same layouts/converters as
  shipped; s434 already added the decode2 candidate spec.
- H5 known gaps are enumerable and bounded: the recorded
  bench covers only [VM t1] pp128/gen128, chunk 64,
  orig-drop, default f32 — so t2/t4, pp512, long-ctx /
  `--kv f16` decode, sampler, and same-session ggml ratio
  are unpriced for decode2 specifically. Why: s457 scope
  was a quiet candidate gate, not a full matrix.

## 0. Decision (Jon, one of)

- [x] Promote decode2 as shipped (pointer flip, §2) — Jon decided
  2026-12-28 08:06 IST, execution row s660, or
- [ ] Hold: keep `engine-v19-kvauto` shipped, decode2 stays
      candidate (e.g. pending a §1 optional gate), or
- [ ] Reject: park decode2 (record why; pp cost is the only
      measured downside, −1.8% paired [VM t1] s457).
- Not bundled with this decision: foreign-C VNNI trust,
  Qwen 3.5/3.8/4 downloads, threading/long-ctx work —
  separate calls, as in the kvauto round.

## 1. Evidence already in hand / optional gates

Already recorded (no rerun needed to decide):

- [x] Quiet paired bench s457 [VM t1]: 5 rounds AB/BA,
      taskset -c 3, pp128/gen128, `--prefill orig-drop
      --chunk 64`, default f32, load 0.94–1.06. Medians
      shipped pp 67.80 / dec 31.90, decode2 pp 66.43 /
      dec 33.74 tok/s; paired pp **0.9825**, decode
      **1.0639** (`archive/bench-decode2/README.md`, hypotheses
      pre-registered and checked there).
- [x] Identity [VM t1]: gen_sha `6f9867799d6f` both engines
      on the bench prompt; Paris verify leg true both
      (`archive/bench-decode2/results.json` verify entries).
- [x] Candidate gates ALL PASS (`engine-v19-kvauto-decode2/
      gates.txt`): kv-auto boundary cap4095/4096/4097,
      auto == f32 pin, f16 == `4a9dee8c4031`, bad `--kv`
      rejected, `--score` auto == f32 (316 lines, ppl
      23.2243).
- [x] Kernel-only diff: same layouts/converters, integer
      exact, per-accumulator order unchanged — no repack,
      RSS, or load-time change expected by construction
      (not separately measured for decode2).

Optional, only if Jon wants them before deciding (each
needs its own `## Hypotheses` first, rule 12):

- [ ] pp512 paired [VM t1]: prices the pp cost where
      prefill dominates; pass line to set in advance
      (e.g. paired pp ≥ 0.97) since pp128 showed −1.8%.
- [ ] Decode at long ctx / `--kv f16` paired [VM t1]:
      slice-hoist is in Q4/Q6 matvec, KV path untouched,
      so expect the +6% to hold; unmeasured.
- [ ] t2/t4 paired [VM]: shipped engine is t1-shaped;
      only relevant if a threaded variant is next.
- [ ] Same-session interleaved ggml leg [VM t1] if a new
      "% of ggml" headline is wanted — never derive it by
      chaining s457 decode2/shipped × bench-fair6
      shipped/ggml across sessions.
- [ ] Sampler/temp + QA spot check on candidate: identity
      pins imply identical greedy output; temp path shares
      the same kernels, unpriced for decode2.

## 2. Promotion PR (only on Jon's go; pointer flip only)

### Promotion hypotheses (s660, written before verification runs)

Jon rule 12, 2026-12-28 08:10 IST, before any s660 run:
- HP1 identity [VM t1]: `engine-v19-kvauto-decode2/check.py`
  ALL PASS — f32/auto gen_sha `6f9867799d6f`, f16
  `4a9dee8c4031`, kv-auto boundary cap4095 f32 / cap4096+
  f16, `--score` byte-identical. Why: kernel-only transform,
  pins already ALL PASS in `gates.txt` (s547 H1).
- HP2 tools green: `check_promotion_prep.py` (updated to
  decode2 round), `check_transforms.py`, `check_links.py`,
  `check_notebook.py` all pass on the flipped tree. Why:
  pointer flip only; every assertion updated in same PR.
- HP3 CI green [GH Actions]: python + unproved jobs pass,
  unproved builds decode2 with simplify notes ≤1. Why:
  same engine.rt family, 1 known f16-attn note (s149/s314).
- HP4 merged-main verify [VM t1]: promoted dir builds
  unproved -O3 pinned compiler, Paris QA correct,
  pp128/gen128 gen_sha f32/auto `6f9867799d6f`, f16
  `4a9dee8c4031`. Why: identical pins to previous shipped.
- HP5 no speed claim re-measured in s660: shipped headline
  stays s457 paired decode 1.0639x / pp 0.9825x [VM t1];
  s660 runs are identity gates, not benches.

- [x] Claim a fresh kanban row first; only own rows edited;
      done-note = evidence (s457 paired numbers, gen_sha
      pins, PR #).
- [x] Notebook rule 11 (CLAUDE.md), same PR:
      `notebooks/llm-rattle-bench-colab.ipynb` parameters
      `ENGINE_DIR` → `engine-v19-kvauto-decode2`,
      `ENGINE_BIN` renamed to match, shipped-vs-candidate
      prose + reference numbers in `notebooks/README.md`
      refreshed (decode2 spec already exists, s434),
      outputs cleared. Reference numbers stay labelled
      [VM t1] s457; Colab numbers only from a Colab run.
- [x] `README.md`: shipped-engine line + "Run the shipped
      engine" section → decode2 dir; kvauto becomes
      previous shipped (keep its bench numbers as labelled
      history, never cross-compared).
- [x] `STATUS.md`: new dated entry (promotion date, main
      sha, s457 numbers); `docs/INDEX.md`: shipped row +
      snapshot bump; candidate README status → shipped.
- [x] CI: `.github/workflows/ci.yml` unproved build step
      builds the shipped dir — point it at decode2 (build
      log simplify-note budget rechecked, max 1) or keep
      both dirs building; either way CI green on the PR
      (proved Bazel job skips on ordinary PRs by design).
- [x] `tools/check_promotion_prep.py`: update shipped
      pointer assertions (notebook `ENGINE_DIR`, README
      line) and candidate list to the decode2 round, or
      retire it explicitly — it must not keep asserting
      kvauto-as-shipped after the flip. Run it plus
      `tools/check_transforms.py`, `tools/check_links.py`,
      `tools/check_notebook.py` green before merge.
- [x] Identity suite on the exact promoted tree:
      `cd engine-v19-kvauto-decode2 && python3 check.py`
      — gen_sha f32 `6f9867799d6f` / f16 `4a9dee8c4031`,
      kv-auto boundary, score byte-identical. (Builds to
      `/tmp/lean51` per `build.sh`; pinned compiler.)
- [x] No extra transform stacked in the promotion PR;
      future engine work rebases onto decode2 `engine.rt`.

## 3. After merge

- [x] Verify on main [VM t1]: build promoted dir unproved
      -O3 pinned compiler, Paris QA + pp128/gen128 gen_sha
      f32/f16/auto. Done s660 on merged main `6755d80`
      (PR #288): Paris correct; gen_sha f32/auto
      `6f9867799d6f`, f16 `4a9dee8c4031`.
- [ ] Colab notebook executed once end-to-end with the new
      default; numbers labelled [Colab tN], ggml ratio only
      same-session interleaved. PENDING s660: Colab MCP
      (colaboratory.googleapis.com) returned HTTP 401 invalid
      authentication credentials 2026-12-28; tunnel route
      uses a google.com subdomain, which Jon's rule forbids
      (only *.prod.r.colab.dev + googleapis.com). No Colab
      numbers claimed; promotion not blocked on this.
- [x] Kanban announce: shipped = decode2, decode +6.4% /
      pp −1.8% paired [VM t1] s457, flags unchanged
      (`--kv f32|f16|auto`, default f32, auto T=4096).
      Done in s660 done-note + announce event.

## Rollback

Revert the pointer PR (notebook/docs/CI back to
`engine-v19-kvauto/`, untouched; gen_sha identical either
way, no format migration, no flag loss — decode2 changes
kernels only). Rollback cost is exactly the +6.4% decode
[VM t1] s457; it re-exposes no correctness issue, unlike
the v17 rollback in the kvauto round.

## Promotion hypotheses checked (s660)

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| HP1 | check.py ALL PASS, pins f32/auto `6f9867799d6f` f16 `4a9dee8c4031`, boundary, score identical | ALL PASS [VM t1]: boundary cap4095/4096/4097, score 316 lines ppl 23.2243 | held |
| HP2 | tools green on flipped tree | check_promotion_prep ALL PASS; check_transforms 36/36; check_links 407 md 0 broken; check_notebook 25 cells 0 outputs 35 specs OK | held |
| HP3 | CI green, decode2 simplify ≤1 | PR #288 [GH Actions]: python success, unproved success, proof suites success, proved skipped by design | held |
| HP4 | merged-main Paris + gen_sha f32/f16/auto pins | main `6755d80` [VM t1]: Paris correct; f32/auto `6f9867799d6f`, f16 `4a9dee8c4031` | held |
| HP5 | no new speed claim; headline stays s457 | s660 runs identity-only; shipped headline decode 1.0639x / pp 0.9825x paired [VM t1] s457 | held |

Colab end-to-end: pending, auth 401 via googleapis MCP;
no [Colab tN] numbers exist for decode2 yet.

## Hypotheses checked

s547 verification pass (docs audit only; no engine run, no
new speed claim; recorded numbers keep [VM t1] labels):

| # | Predicted | Measured / found | Verdict | What it changes |
|---|---|---|---|---|
| H1 | gates ALL PASS, pins `6f9867799d6f` / `4a9dee8c4031`, boundary + score exact | `gates.txt`: 18 PASS lines, 0 FAIL, ALL PASS; pins, cap4095/4096/4097, score 316 lines ppl 23.2243 all present | held | identity gate needs no rerun to decide; rerun only on promoted tree (§2) |
| H2 | paired pp 0.9825 / dec 1.0639, all dec pairs > 1.04, one pp outlier ~0.91 | recomputed from `results.json`: pp pairs [0.9656, 0.9855, 0.9825, 0.9078, 0.9961] med 0.9825; dec pairs [1.0928, 1.0639, 1.0718, 1.0441, 1.0488] med 1.0639; load1 0.94–1.06; gen_sha identical, Paris verify true both | held | s457 headline quotable as-is; pp cost is median-real but noisy (r4 0.9078) |
| H3 | pp128/gen128 total ~3% better, break-even ≪1 gen/pp token | from medians: 5.900 s shipped vs 5.721 s decode2 = −3.0% total; break-even 0.18 gen tokens per prompt token | held | promotion case does not need pp parity; only pp-heavy/gen-short workloads lose |
| H4 | all shipped pointers still kvauto, decode2 notebook spec exists, pointer-flip only | notebook `ENGINE_DIR="engine-v19-kvauto"` + decode2 spec at line 222; README:162 kvauto shipped; CI builds `engine-v19-kvauto/engine.rt`; `check_promotion_prep.py` still asserts kvauto round; `check_links` 0 broken, `check_notebook` OK (35 specs), `check_promotion_prep` ALL PASS, `check_transforms` 33/33 incl. decode2 | held | §2 flip list is complete as far as grep reaches; prep tool must be updated/retired in the same PR or it will fail post-flip by design |
| H5 | gaps = t2/t4, pp512, long-ctx/f16 decode, sampler, same-session ggml | s457 scope confirmed pp128/gen128 chunk64 orig-drop f32 [VM t1] only; no decode2 rows for the listed axes found in bench/engine dirs | held | gaps listed as optional §1 gates for Jon, none silently assumed |

Net: decode2 is decision-ready on recorded evidence —
decode +6.4% / pp −1.8% paired [VM t1] s457, identity
exact, promotion is a pointer flip with a clean rollback.
Remaining unknowns are workload-shape (pp-heavy) and
unpriced axes above, not correctness. **Not promoted;
Jon decides.**
