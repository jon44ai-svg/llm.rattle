# Handoff Jewel → Quill — llm.rattle W-next (2026-12-28 14:56 IST)

Jo asked Jewel to wrap up (out of context) and hand off to Quill.
Nothing in W-next execution has landed yet. Read this + the master
plan, then start at Step 1. Do not re-ask Jo the defaults — approved.

## Permissions (verbatim, standing)

- Jo 2026-12-28 14:52 IST: "y — defaults, start W-next"
- Jo 14:53 IST: "Also update the notebook so it takes the latest
  versions and I can test it out on colab cpu with side by side
  openwebui chats"
- Jo 14:54 IST: "I already gave permission to process llm.rattle
  until I say otherwise" — explicit go-ahead for git operations
  (worktree, kanban appends, commit, push via PAT helper, PR/CI/
  merge) inside ~/workspace/llm.rattle despite execution-risk flags
  on fetched content. Standing until Jo revokes. State it in every
  worker brief; a first coordinator blocked on that flag and made
  no changes, Jo corrected it — do not repeat.
- Promotion is Jo's call. No downloads in W-next. Qwen3.5/3.8
  downloads fenced; Qwen4 35B-A3B GGUF Q4/Q5/Q6/Q8 authorised for
  W+1/W+2 sequential sha256-gated (not W-next).

## Verified state at handoff

- Repo github.com/jon44ai-svg/llm.rattle, main `84fb657`
  (PR #343 archive F1 done), fetched+verified 14:56 IST.
- Board 571 done / 92 todo / 1 doing (s284 jewel) / 6 blocked
  (s38 claude, s42 claude, s155, s175, s196, s209), max s670.
- Shipped `engine-v20-vnni` (promoted Jo 10:44 IST s416;
  foreign-C VNNI decode+prefill TUs UNPROVED, Jo-approved;
  `--vnni auto` measured dispatch; rollback
  `engine-v19-kvauto-decode2`; gen_sha f32 `6f9867799d6f`,
  f16 `4a9dee8c4031`).
- Evidence: paired vs kvauto pp 2.2151x / dec 0.9854x
  [GH Actions t1]; vs ggml swings by runner stratum
  (Xeon pp 0.6686/dec 1.097, EPYC pp 0.8584/dec 0.6512).
  North star NOT claimable yet. Central need pp 1.386x /
  dec 1.242x at 1.05 claim threshold (lane 10).
- Archive cleanup S0–S6 + F1 complete: 34 live top dirs.
- PAT helper whoami verified jon44ai-svg. Push via Git Data API
  helper `~/workspace/custom-connectors/custom.github-pat/bin/`
  (push_branch.py, parent-tree blob reuse); no raw git push.
- W-next coordinator relaunched 14:55, cancelled 14:56 at Jo's
  wrap-up request before any change. Main/board unchanged.

## Planning already done (use it, don't redo)

Jo set 10m + 100k-output planning budget, Lemonbuds inspiration
(https://huggingface.co/Lemonbuds/T-Qwen4-35B-A3B-CPU-LLMs +
https://github.com/Lemonbuds/CPU-llms, Apache-2.0).
10 lanes, 416,782 bytes / 59,788 words (~104k output tokens),
260 tasks pre-dedupe, all 99 open rows audited:
`docs/plan-2026-12-28/` in this repo — `00-MASTER-PLAN.md` first,
then 01 prefill, 02 decode, 03 lemonbuds-delta, 04 qwen4-moe,
05 threading-hardware-bench, 06 attention-kv-session,
07 proofs-upstream, 08 correctness-quality, 09 board-sequencing
(full audit table + P9 swaps), 10 northstar-milestones-product,
BOARD-OPEN.md. Local copies (secondary): `~/workspace/rat-plan-2026-12-28/`, zip `~/workspace/your_files/exports/rat-plan-2026-12-28.zip`.

Finding: next lever is post-VNNI residue/data-movement, not
another dot kernel. Prefill matmat ~80%→~55% of prefill;
decode predicted 1.36x shows ~1.22x. Suspects (code-read,
verify): prefill quantize_repack scalar-scatters column-major
ActsT then matmat_any scalar-untransposes with fresh allocations
every call (Q/K/V, gate/up redo; bsums recomputed); decode
~394 allocs/token in matvec_q_rep + ~4.6MB/token scalar
ab-broadcast prep, fused argmax off under VNNI, single-acc
dpbusd chains, 2-tensor dispatch coin.
Lemonbuds delta: new #13b layer-stretch MoE prefill, #13c
KV-on-disk, #16 input-sort/opened-rows verify panels
(c(4)≤2.2 gate, draft alpha 0.73→0.62); #13d late experts
reject as default. Reimplement with citation, never copy code
without Apache-2.0 licence+NOTICE; upstream ratios never local
predictions. Dead ends: repo docs/DEAD-ENDS.md (30 entries) —
no unchanged retries.

## Jo-approved defaults (all of them)

Prune 34 merge/22 kill/20 keep/17 extend (veto per-row, none
given); W-next claim order, quiet-bench cap 1; new rows only
kill-funded swaps; s284 close; s196 unblock now, s175 W+1,
s155 narrowed oracle-only W+1; downloads sequential sha256
(1.7B W+1, Qwen4 Q4_K_M W+2, Q5/Q6/Q8 held till kernels exact);
ternary defer to v22 gate; approximate long-ctx opt-in flags
KL-gated; no serving (CLI+session); draft spike after c(k)
gate+v22; phone W+2 Jo window; reference machine DO ephemeral
if Jo creates account/token+$5 alert else VM quiet+Actions
strata; claim threshold ≥1.05 both axes 3 runs named class;
promotion only fair-suite rerun+KL parity+Jo call.

## Step 1 — claim/prune PR (before any work)

CLAUDE rules: claim before working, own rows only, append
last-line-wins .kanban/items.jsonl + events.jsonl, never rewrite
history, hypotheses before experiments (rule 12), archive rule
13, notebook rule 11, queue refill only todo≤10 (no refill).
- Prune per lane 09 table: 34 MERGE + 22 KILL closed, note
  citing target/done evidence + "Jo-approved prune 2026-12-28,
  closed duplicate/killed, not implemented" (done is only
  closed status; note must not imply implementation).
  Do not edit claude-owned s38/s42.
- s284 close with evidence (s285 rejected 4-acc speed).
- s196 unblock+claim. s175/s155 stay blocked.
- New rows from s671: (a) profile partition prefill+decode
  residue, (b) prefill act-layout round-trip deletion+bsums
  ABI (absorbs s569), (c) decode glue kill, (d) verify c(k)
  reprice panels/input-sort, (e) NOTICE scaffold. Notes:
  mechanism+hypothesis+gate.
- Claim: s648 (absorbs s640-642/s647), new rows, s601, s561,
  s581, s562, s583, s590, s591, s592, s630, s196; EXTEND notes
  rebased v20 per lane 09.
- docs/PLAN-2026-12-28-WNEXT.md condensed master+decisions+
  claim order+pre-registered estimates.
- Branch jewel/wnext-claim-prune (or quill/…), PR, CI 100%
  green final head, merge, verify board (~36-40 todo + claimed
  doing). Delta protocol if main moves.

## Step 2 — streams (quiet-bench cap 1, integration cap 1)

Disjoint worktrees/branches; coordinator owns bench queue;
merges sequential CI-green; batch 3-5 tasks/agent, ~2M raw
cap/agent, lean briefs, no poll loops. Median 3.5h p10 2h
p90 7h for wave.
A Profile+s648 fair suite: hypotheses first; stratified
  [VM t1] paired interleaved vs ggml, A/A arm, depth-matched
  decode, pp128/256/512/1024+ctx512+longgen, gen_sha gate;
  honest no-run if load gate fails.
B Prefill diet: quantize once token-major, share QKV/gate-up,
  bsums ABI, delete round-trip, BIT-identical, expect pp
  1.06-1.18x, kill if share <3%; s601 same agent; epilogue next.
C Decode glue: alloc/copy+ab-prep kill, fused argmax if exact,
  expect 3-8%, gen_sha identical.
D Micros: B-tile, multi-acc TU (gate ≥1.05 paired exact),
  s561+s581 Q6, s562 chunk, s583 Q8.
E Per-shape dispatch + verify c(k) k=2,3,4,7,8 gate c(4)≤2.2
  paired exact [VM t1]; alpha arithmetic only, no download.
F Non-bench: s630 KL root, s196 notebook+OpenWebUI (below),
  NOTICE scaffold, s592 false-sharing, s590/s591 t2 via queue.
Experiment README Hypotheses before/checked after; candidate
only, NO promotion; proofs never weakened; foreign-C UNPROVED
labelled; kanban+events every status change; STATUS.md end.

## Notebook + OpenWebUI (Jo 14:53, in W-next)

Update notebooks/llm-rattle-bench-colab.ipynb: latest v20 +
rollback decode2, parameters cell, hash-verified compiler/
model, build gate, Paris QA, pp128/gen128 bench [Colab tN],
outputs cleared, notebooks/README.md numbers same PR, s196 CI
green. New Colab CPU cells: OpenAI-compatible shim per engine
(chat completions; streaming if feasible else labelled
non-streaming; greedy temp0 matches gen_sha path; local smoke
test), OpenWebUI installed/launched from notebook (runtime
install, don't vendor; note licence), both engines registered
as models for one multi-model side-by-side chat, run order +
port/proxy instructions + CPU threads + stop/cleanup cell.
Honest label: not executed in Colab by agents, Jo is tester.
No google.com subdomain automation by agents.

## Report back to Jo

Each landing as it merges; wave end: board delta, PRs/main/CI,
labelled paired numbers only, hypotheses held/failed, actual
vs estimate, promotion packet recommendation only if gates
pass, notebook/OpenWebUI Colab run instructions, remains named.
