# Docs audit (s359, 2026-12-27)

Snapshot: main `e3a5d12` (lean waves 1–8 merged, s260–s355).
Method: `tools/check_links.py` + programmatic cross-check of
top-level dirs and `docs/*.md` against `docs/INDEX.md` mentions.
No bench run; numbers below are counts, not measurements.

## Results

- Markdown: 205 files before this audit + QUEUE-FINAL (207
  after), 55 relative links, **0 broken** (`check_links` PASS,
  re-run after edits — see commit).
- Top-level dirs: **134/134** mentioned in INDEX (0 missing).
- `docs/*.md`: 30 before this audit; 2 were missing from INDEX
  — `CI-AUDIT-FINAL3-2026-12-27.md` (s354) and
  `PROOF-HARNESS-AUDIT.md` (s353) — both added by s360, plus
  this audit and `QUEUE-FINAL.md` (s361). INDEX itself is the
  only self-referential omission, by design.
- Shipped-pointer consistency: INDEX, notebook README audit
  (s347) and promotion-prep gate (s335) all still name
  **engine-v17** shipped, no v19 candidate promoted. No doc
  found claiming promotion, Colab numbers, or phone numbers
  that do not exist; those remain explicitly owed/gated.
- Promotion wording: PROMOTION-DECISION final4 (s344) offers
  B+ (kvauto, if Jon accepts opt-in `--kv auto` T=4096) else
  B (optstrict-kvguard); ADOPTION (s345) and FINDINGS (s346)
  carry the same ask and the s332 quiet numbers (dec paired
  1.040 [1.008, 1.076] f32 / 0.960 f16 [VM t1]). INDEX open
  gates updated to match (s360).

## Stale lines fixed (s360, INDEX only)

Historical wave text is left alone; only present-tense index
rows that contradicted completed quiet benches were fixed:

1. ADOPTION row "gated on quiet run" → quiet complete
   (s272/s296/s332), decision is Jon's policy call.
2. `archive/engine-v19-guards/` "quiet bench must price finite loop"
   → priced inside combine/optstrict/kvauto quiet runs.
3. `archive/engine-v19-full/` "quiet run must price guard loop + t1
   concat" → superseded stack, priced via successors.
4. `archive/engine-v19-full-kvflag/` "gated on quiet run both modes"
   → superseded by combine-strict/optstrict/kvauto, all
   quiet-priced [VM t1].

Left as historical record (not present-tense claims):
FINDINGS wave text "unconditional default still gated on
quiet speed rerun" (s149/s188 era; since priced — f16
short-ctx cost real, dec 0.954–0.991 [VM t1], f16 stays
opt-in), and per-dir READMEs describing their own gate at
creation time. INDEX is the present-tense map; dir READMEs
are the evidence record.

## Remaining doc debt (honest)

- Colab notebook never run end-to-end: no [Colab tN] numbers
  anywhere; docs say so wherever the notebook is cited.
- Long-ctx KV-f16 ctx4096 speed still owed (4 memory-blocked
  no-runs); docs cite RSS exact, speed unclaimed.
- ID collisions in prose (CLAUDE rule 10 s308/s320–s322 vs
  lean kanban rows) are flagged in queue docs, not renumbered
  — renumbering is Jon's call, docs must not silently fork ids.
