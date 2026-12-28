# Queue batch 2 — 2026-12-27 (s226)

Snapshot: base `6c171b1` (PR #92 merged), `.kanban/items.jsonl`
last-line-wins. This doc does not edit the kanban; proposed rows are
for the parent/Jon to add or reject. Successor to
`docs/QUEUE-AUDIT.md` (s195, batch 1).

## Counts

| Status | Count |
|---|---:|
| done | 181 |
| todo | 26 |
| doing | 7 |
| blocked | 7 |
| total | 221 |

Headline: batch 1 worked — claimable work was refilled in waves and
landed (s198–s221). The 26 todo are the same gated/stale rows s195
found; **0 of them became claimable**. Batch 2 below is the next
12–20 claimable tasks, per s195's refill-in-batches rule (not a
nominal 100).

## Batch 1 disposition (s195 proposals 1–20)

Done since the audit: slim Q6 negative (s198), autotune prototype
(s199), verify spike gate-fail (s200), arena prototype (s201),
parallel load (s202), real-KV Q8 replay — per-row fails (s203),
larger ppl corpus (s204), QA suite (s205), GGUF fuzz (s206),
tokenizer fuzz (s207), extreme guards P0 (s208), llama restore pack
(s210), transform-smoke CI (s211), upstream drafts (s212), release
notes (s213), archive/bench-quiet v19 candidates (s214), findings update
(s215), kchan128 prototype (s216), guards/parload into v19
(s217/s218), notebook v19 (s219), CI fuzz smoke (s220), adoption
packet four decisions (s221).

Still open from batch 1, carried into batch 2 below: quiet paired
run (s190/s214 harness ready, run owed), v19 promotion (Jon's
call), KV-f16 flag mechanics, measured-dispatch integration,
hugepage in-engine A/B (upstream-blocked), producer P1/P2,
upstream filing, Colab notebook actual run.

In flight outside this snapshot: wave 13 (s222 full stack,
s223 QA candidates, s224 ppl v19, s225 docs index, s226 this doc,
s227 quiet attempt 2) — batch 2 must not duplicate those.

## Todo / blocked — unchanged, still not claimable

- **Lane**: s32 Q6_K asm (commandcode). **Other agents**: s136/s140
  doing (commandcode), s38/s42 blocked (claude).
- **Download-gated**: s69/s167 (1.7B, duplicates — retire s69),
  s168 (4B, RAM check first), s106–s111/s113–s115 (Qwen
  3.5/3.8/4). All need Jon's authorisation.
- **Stale overnight ops**: s96–s104, s177; s99≡s178 Gofile
  deletion needs Jon's explicit approval. Archive/dedupe.
- **Phone**: s179/s180 need Jo's realme; s209 phone pack blocked
  on worktree execution-risk go-ahead (same family: s155 embedding,
  s175 RMSNorm proof, s196 CI notebook validation).
- **llama.cpp**: s164/s165/s166 blocked on restoring pinned
  `2d190d496`; s210 pack makes it one authorised download+build.

Kanban hygiene owed: s216/s217/s218 show `doing` in this snapshot
although their dirs are merged on main — mark done with PR refs in
the next kanban batch.

## Proposed batch 2

A = adoption/north star, B = correctness/proof, C = infra/prep.
"Claimable" = no lane/download/device/Jon-decision gate today.
Every row keeps the standing rule: bench/test gate in title or
note, machine+threads label on any number, gen_sha
`6f9867799d6f` for bit-identical claims.

### A — adoption & speed

1. **Promotion execution** (after s227 quiet run + Jon's call):
   default-engine pointer to promoted stack, notebook params same
   PR (rule 11), release notes finalised. Gate: quiet paired
   median/min per `archive/bench-quiet/README.md` adoption rule recorded;
   rollback pointer documented. *Gated: Jon + quiet window.*
2. **KV-f16 runtime flag** `--kv f16` in promoted stack (today a
   separate dir, s192): fix fused-argmax/`--score` interaction,
   `kv16_load` inf/NaN assert-or-document, simplify note
   disposition. Gate: flag-off gen_sha identical, flag-on ppl
   21.9530 + corpus gate (s204) reproduced. *Claimable.*
3. **Parload t1 concat fix**: disjoint-slice fill, remove ~10% t1
   fragment copy (s202/s218). Gate: gen_sha identical at
   load-threads 1/2/4, paired warm load t1 ≤1.00 vs serial,
   t2/t4 gain retained [VM]. *Claimable.*
4. **Measured dispatch integration**: s199 autotune policy into
   engine startup (never widest-first; VNNI-256 decode here).
   Gate: CPUID+XCR0 ladder unit tests, checksum-gated fallback,
   paired bench both ISA paths available [VM t1]. *Claimable.*
5. **Long-ctx KV-f16 bench** ctx4k/8k quiet paired vs f32.
   Gate: loadavg-gated, decode/prefill medians + RSS; settles
   default-on-long-ctx (adoption decision 2). *Claimable when
   quiet window exists; else harness-ready like s190.*
6. **VNNI/tlane verify spike**: only route back to speculative
   after s200 row-lane gate-fail (c(k=4)≈4.2 vs ≤2.2). Gate:
   c(k=4) ≤2.2 paired + bit-identical logits, else speculative
   stays NO-GO permanently. *Claimable.*
7. **kchan128 ctx32k bench**: s216 = bytes-only win at ctx≤4k
   (0.87–0.92× vs f16); ctx32k is the only regime that could
   cross 1.0. Gate: paired ctx32k [VM t1], quality replay pass
   already in hand; integrate only if >1.0 or memory-bound
   target named. *Claimable, low priority.*
8. **Hugepage arena in-engine A/B**: s201 layout (99.9%
   THP-coverable) + s156 speed evidence. Gate: upstream
   `advise_pages` or labelled workaround, quiet paired,
   gen_sha identical. *Gated: upstream ask 02.*

### B — correctness & proof

9. **Producer P1 memcmp gates**: fused RMSNorm+quantize and
   prefill repack quantize vs scalar `quantize_block`
   (PRODUCER-OBLIGATIONS P1). Gate: memcmp incl. ties/zero in
   CI before any adoption. *Claimable.*
10. **GGUF metadata validation at load**: discharge `eps > 0`,
    shape guards (`rows%64/32`, `cols%256`) at loader instead of
    per-kernel requires (P2). Gate: s206 fuzz corpus still
    clean-rejects, valid model gen_sha identical. *Claimable.*
11. **GGUF fuzz round 2**: s206 gaps — corrupt tensor *data*
    numerics, consistent-but-wrong shape sets, huge-ctx KV
    sizing at gen>1. Gate: no crash/OOB/timeout; accepted cases
    catalogued inert-or-flagged. *Claimable.*
12. **f32 spec lemmas**: `nearest_int` rounding, `to_bits`
    mantissa, exp monotonicity A2 — blocks quantize/softmax
    machine check (P1 extraction step 1). Gate: lemmas stated
    + grid-tested or proved; upstream ask drafted. *Claimable.*
13. **Quantize crate extraction**: `quantize_block` q4k-block-
    style, ensures AllQ8×BsumsOf under H. Gate: prover green in
    CI, no axiom weakening. *Claimable after 12, or scoped to
    what 12 unblocks.*
14. **QA suite in CI subset**: s205 harness, fast deterministic
    subset (no model download in CI — synthetic/stub or cached
    artifact decision stated). Gate: CI green <2 min added,
    failures name prompt id. *Claimable.*

### C — infra & prep

15. **File upstream P1 drafts** 01 (vector cast) + 02
    (`advise_pages`) from `docs/upstream/`. Gate: issue links
    recorded in UPSTREAM-ASKS.md, workaround-removal criteria
    stated. *Gated: Jon files or authorises.*
16. **llama.cpp restore execution** per s210 pack, then run
    s164/s165/s166 deltas. Gate: pinned `2d190d496`
    hash-verified, three deltas quoted [VM t1] or misalignment
    diagnosed. *Gated: Jon download/build go-ahead.*
17. **Colab notebook actual run**: notebook is validated but
    never executed in Colab. Gate: end-to-end run recorded,
    gen_sha matches, paired candidate table [Colab tN].
    *Gated: Jo/Colab session; never google.com subdomains.*
18. **Kanban hygiene batch**: retire s69 (dup s167), dedupe
    s99/s178, archive s96–s104, mark s216–s218 done. Gate:
    counts before/after in PR body, no other rows touched.
    *Claimable (parent-owned edit).*

## Sequencing

Claimable now, in rough value order: 2, 3, 4, 9, 10, 11, 6, 14,
12, 5 (quiet-dependent), 7, 18. Decision-gated and highest
leverage: 1 (promotion), 16 (llama deltas), 15 (upstream P1s) —
each is one Jon/Jo decision away and unblocks more than any
claimable row. Re-audit when claimable ≤5; keep gated rows'
notes explicit so claim scans don't recount them as available.
