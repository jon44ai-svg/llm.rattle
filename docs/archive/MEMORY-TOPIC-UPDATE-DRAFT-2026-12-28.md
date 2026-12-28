# Memory/topic update draft — llm.rattle (s103, 2026-12-28)

Draft only. This file is the s103 deliverable: a proposed update for
`~/memory/topics/llm-rattle.md` (and, if Jon/coordinator wants, one
curated line for `~/MEMORY.md`). It does **not** edit either memory
file, `STATUS.md`, or the kanban. Sources: `STATUS.md` at HEAD
`67b6ad5` (entries 00:52 and 01:35 IST) and `.kanban/items.jsonl`
(last line per id wins) at the same HEAD, read 2026-12-28 ~02:47 IST.
Numbers are [VM t1], Qwen3-0.6B Q4_K_M, unless labelled otherwise;
paired ratios are the quotable figures where load/steal moved.

## Hypotheses

Written before synthesising STATUS/board into a verdict (Jon's
overnight rule, CLAUDE.md rule 12). This is a docs task, so the
hypotheses are about what the sources will support:

- H1: STATUS + board agree on the shipped engine and its identity
  (`engine-v19-kvauto`, default `--kv f32`, gen_sha `6f9867799d6f`),
  with no promotion recorded since s428 — because promotion is
  Jon's call and the overnight hard gates forbid it.
- H2: The north star (faster than ggml, same hardware) is still not
  reached: best paired [VM t1] ratios vs ggml b13368 stay below
  ~0.60 prefill and ~0.85 decode, so the verdict must say so plainly.
- H3: At least one unpromoted candidate beats shipped on decode by
  >5% paired with identical gen_sha (decode2, per STATUS 01:35),
  making "candidate awaiting Jon" — not "shipped" — the correct
  memory wording.
- H4: Board state is internally countable and mostly done
  (>400 done, todo in the low tens, blocked = the known gated set),
  but STATUS lags the board (STATUS stops 01:35 IST; board rows run
  past it), so the draft must flag STATUS as stale rather than treat
  it as complete.
- H5: Several closed levers (nulls/NO-GOs) are recorded with gates,
  so the update can list dead ends as settled, not reopen them.

## Verdict summary (from STATUS + board)

- **Shipped:** `engine-v19-kvauto` (s428, PR #233, main `0b247fe` at
  promotion; baseline bench main `7882706`, PR #236). Default
  `--kv f32`, gen_sha `6f9867799d6f`, `--kv f16` `4a9dee8c4031`,
  `--kv auto` opt-in at cap ≥4096, Paris correct. No promotion since.
- **Vs ggml (north star not reached):** bench-fair6 [VM t1] paired
  A/C 0.5382 pp128 / 0.7734 decode (medians 65.75/30.55 vs ggml
  b13368 120.17/39.50 tok/s, loadavg 2.54→1.48, absolutes
  steal-affected); pp512 paired 0.5227 / 0.6695 (s411). Prefill
  matmat remains the main gap (~1.9x), decode second.
- **Best candidate, not shipped:** `engine-v19-kvauto-decode2`
  (s457, quiet [VM t1] load 0.94–1.06): paired decode **1.0639x**,
  prefill 0.9825x vs shipped, gen_sha identical, Paris correct.
  s433 decode2/ggml paired 0.5736 pp / 0.8124 decode (load ramped,
  paired only). Promotion is Jon's call.
- **Other unpromoted candidates:** chat prefix reuse turn-2 prefill
  4.97x paired, contended (s424); tokenizer user_defined fix golden
  578/578 mode A (s456, after s435 narrow fail 577/578); threaded
  candidate exact t1/t2, decode inconclusive (s447); SIMD kv_write
  f16 paired 1.0261 exact, confirm owed (s423).
- **Settled nulls / NO-GOs:** multi-query KV-slab reuse 0.64–0.81x,
  gate 1.3 not met, parked (s419); small-N verify cost near-linear
  c2=1.547 c5=4.091 c8=7.067, speculation NO-GO (s425); lane16
  prefill 1.118x time vs lane8, not faster (s407); s425/s419 class
  also in `docs/DEAD-ENDS.md` (20 closed levers, s431).
- **Quality/correctness:** KL vs ggml exact mean 0.0498, top-20
  overlap 17.78, worst pos30 KL 0.318 — divergence above accumulation
  noise (s430). Arch-params audit 26/26 synthetic non-0.6B
  run-or-clean-reject (s449). Load mode: orig RSS ~873 MiB vs repack
  ~513 MiB, no mmap mode exists, gen_sha unchanged (s452/s458;
  orig/repack pp 1.0981, decode 1.0419 paired, load ramped).
  Long-gen gate PASS 4096 tok, wall 332.91 s, 12.48 tok/s with
  long-ctx degradation (s432).
- **Board at HEAD `67b6ad5`:** 458 ids — 424 done / 23 todo /
  6 blocked / 5 doing. Doing = s99–s103 (legacy overnight wrap rows,
  quill). Blocked = s38/s42 (claude, ref-only) + gated s155/s175/
  s196/s209 (jewel, need Jon go-ahead). s454 (08:00 IST fair bench,
  jewel) is todo. Todo 23 is above the ≤10 refill trigger, so no
  refill is owed by rule 7 at this snapshot.
- **Hard gates still in force (STATUS 00:52):** no foreign-C VNNI,
  no Qwen 3.5/3.8/4 downloads, no s155/s175/s196/s209, no engine
  promotion without Jon. Overnight wrap 07:30 IST for Jewel;
  s454 08:00 bench is Jewel's.
- **Staleness flag:** STATUS.md ends at 01:35 IST (s457); board rows
  s433/s450/s456/s458 and wave9 outcomes postdate or sit outside it.
  Anyone updating memory from STATUS alone will miss them — cite
  board rows alongside STATUS, as done here.

## Proposed topic-file paragraph (paste-ready, not applied)

> Dec 28 overnight (to ~02:47 IST, HEAD `67b6ad5`): shipped engine
> unchanged `engine-v19-kvauto` (default `--kv f32`, gen_sha
> `6f9867799d6f`, `--kv auto` opt-in cap ≥4096; s428). Fair bench
> bench-fair6 [VM t1] paired vs ggml b13368 0.5382 pp128 / 0.7734
> decode (pp512 0.5227/0.6695, s411) — north star not reached,
> prefill matmat main gap. `engine-v19-kvauto-decode2` candidate
> (s457, quiet [VM t1]): decode 1.0639x / prefill 0.9825x paired vs
> shipped, gen_sha identical — promotion Jon's call, not shipped.
> Unpromoted: prefix reuse 4.97x turn-2 prefill contended (s424),
> tokenizer fix 578/578 (s456), threaded exact/inconclusive (s447).
> Nulls: KV-slab reuse parked (s419), speculation NO-GO (s425),
> lane16 not faster (s407); dead ends in docs/DEAD-ENDS.md. KL vs
> ggml mean 0.0498 (s430); arch audit 26/26 (s449); RSS orig ~873
> vs repack ~513 MiB, no mmap (s452/s458). Board 424 done/23 todo/
> 6 blocked/5 doing (458 ids); blocked gated s155/s175/s196/s209 +
> s38/s42 ref-only; s454 08:00 bench Jewel's, wrap 07:30 IST.
> STATUS.md stale after 01:35 IST — read board with it. Hard gates:
> no foreign-C VNNI, no Qwen 3.5/3.8/4 downloads, no promotion
> without Jon. Draft source: docs/MEMORY-TOPIC-UPDATE-DRAFT-2026-12-28.md (s103).

## Proposed curated-memory line (optional, not applied)

> llm.rattle 2026-12-28: shipped `engine-v19-kvauto` (gen_sha
> `6f9867799d6f`); paired vs ggml [VM t1] 0.538 pp / 0.773 decode —
> north star not reached; decode2 candidate +6.39% decode paired,
> awaiting Jon's promotion call; board 424/23/6/5, wrap 07:30 IST,
> s454 08:00 bench Jewel's.

## Hypotheses checked

| # | Predicted | Measured (source) | Verdict | What it changes |
|---|---|---|---|---|
| H1 | Shipped = kvauto, gen_sha `6f9867799d6f`, no promotion since s428 | STATUS 00:52 + s428/s455/s457 notes agree; decode2 explicitly "not shipped" | Held | Memory wording keeps kvauto as shipped; decode2 as candidate |
| H2 | Paired vs ggml <0.60 pp, <0.85 decode; north star not reached | fair6 0.5382/0.7734; pp512 0.5227/0.6695; decode2/ggml 0.5736/0.8124 [all VM t1 paired] | Held | Verdict states gap plainly; prefill matmat stays priority |
| H3 | ≥1 candidate >5% decode, identical gen_sha | decode2 1.0639x decode, 0.9825x pp, gen_sha identical (s457) | Held | Flagged as Jon's promotion decision, with prefill cost noted |
| H4 | Board countable, >400 done, todo low tens; STATUS lags board | 424 done/23 todo/6 blocked/5 doing, 458 ids; STATUS ends 01:35, board to s458 | Held | Draft cites board + STATUS together; STATUS staleness flagged for wrap |
| H5 | Closed levers recorded with gates | s419/s425/s407 nulls with gates; DEAD-ENDS.md 20 levers (s431) | Held | Listed as settled; no reopening implied in memory update |

No hypothesis failed. One caveat the hypotheses did not cover:
several board notes are terse ("see commit", s446/s448) — this draft
does not summarise those rows' substance; the wrap owner should pull
their commits if memory needs NEON/t4-t8 detail.
