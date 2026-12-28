# Gofile cache copies (s99 ≡ s178) — inventory dry-run, no deletion

Status: **docs-only dry-run. Nothing was deleted, no Gofile (or
`google.com`) endpoint was contacted, and no download code/token is
recorded here.** Jon's 2026-12-28 go-ahead quoted to this row covers
building/running engine-v19-kvauto, engine-v19 and ggml for the bench
and overnight kanban work; it is **not** approval to delete Gofile
copies. Deletion still needs Jon's explicit approval naming the
copies, per `docs/QUEUE-HYGIENE.md` and s178's title condition
("after restore verified").

## What s99 is

From the 2026-12-26 Colab proved-build era: a cold Bazel build cost
~1904 s [Colab 2-core], so warm Bazel caches were exported as a
~2.1 GB sha-verified archive (`docs/CACHE-REEXPORT-S98.md`) and public
Gofile copies were used to move it (Jon had no Drive space for it;
download-to-VM was his chosen route). `docs/archive/OVERNIGHT-2026-12-26.md`
closes with "Gofile public cache copies still to delete (Jon
approval)". s99 and s178 are the same deletion; queue hygiene
proposes retiring s99 and keeping s178, whose title carries the
restore-verified condition. That dedupe is a board action for the
coordinator/Jon — this doc does not edit `.kanban/`.

Why deletion is now plausibly safe *in principle* (still Jon's call):
the proved gate also runs on [GH Actions] with `actions/cache`
holding compiler + Bazel caches, so the Gofile copies are no longer
the only warm-cache route (s98). Plausible ≠ verified for the
specific copies: nobody has listed them in this row.

## Hypotheses

Written before the formal inventory scan below (CLAUDE.md rule 12).
All checks are local [VM], tracked files only; no network.

- H1 (no identifiers in repo): tracked files contain zero Gofile
  URLs and zero download codes, so the inventory cannot name the
  copies from the repo alone — identifiers live only in Jon's /
  the original session's records, outside this public repo.
  Pass = URL-pattern scan over `git ls-files` finds 0.
- H2 (mentions are process, not inventory): every tracked mention
  of "gofile" is a queue/process reference (delete-later, gated,
  duplicate row), none is a file listing with name/size/hash/date.
  Pass = classifying each mentioning file yields 0 inventory rows.
- H3 (count unknown): the number, names, sizes and expiry of the
  public copies are not derivable from the repo; any deletion
  checklist must start with Jon supplying/confirming the list via
  an approved route, not with an agent guessing codes.
  Pass = H1+H2 hold (nothing to count from).
- H4 (restore condition): repo evidence shows a replacement warm
  route ([GH Actions] cache, s98) but no record that *these*
  copies were restore-verified and then superseded, so s178's
  "after restore verified" condition is not yet documented as met.
  Pass = no such record found in the mentioning files / s98 doc.

## Inventory (dry-run)

Method [VM]: `git ls-files` (2855 tracked files at scan time),
case-insensitive `gofile` mention count per file, plus a
`https?://…gofile…` URL-pattern count. Contents of mentioning
files were classified by reading the matching lines. No codes are
reproduced (none were found; see Hypotheses checked).

| Candidate | What it is | Identifier in repo | Size/hash in repo | Restore-verified record | Deletable now |
|---|---|---|---|---|---|
| Gofile public cache copy/copies (plural in overnight log; exact count unknown) | ~2.1 GB warm Bazel cache archive parts from 2026-12-26 Colab proved build | none (no URL/code) | archive ~2.1 GB total only; no per-copy size/sha256 | none found; [GH Actions] cache is the replacement route (s98) | **No — Jon approval + copy list required** |

Mentioning files (process references only): `.kanban/items.jsonl`,
`docs/INDEX.md`, `docs/archive/OVERNIGHT-2026-12-26.md`,
`docs/archive/QUEUE-AUDIT.md`, `docs/archive/QUEUE-BATCH2.md` … `QUEUE-BATCH7.md`,
`docs/archive/QUEUE-FINAL.md` … `QUEUE-FINAL4.md`, `docs/QUEUE-HYGIENE.md`,
`docs/archive/RUN-SUMMARY-2026-12-27.md`. (This file adds itself to that set
once committed; counts in Hypotheses checked are pre-commit.)

## Deletion checklist (for when Jon approves; not executed)

1. Jon explicitly approves deletion and identifies the copies
   (names/codes supplied through an approved private route —
   never committed to this public repo, never pasted into a doc).
2. Confirm s178's condition in writing: either a restore from
   these copies was sha256-verified (s98 `--verify` manifest), or
   Jon confirms they are superseded by the [GH Actions] cache /
   a newer export and no session still needs them.
3. List before deleting: per copy — name, size, upload date,
   expiry if shown — recorded in the session handoff to Jon
   (codes redacted), so the deletion is auditable afterwards.
4. Delete only the listed copies, via Jon's account/approved
   route; no other files on the account are in scope.
5. Verify after: re-list; each approved copy gone, nothing else
   changed. Record date + count + total bytes freed in the
   kanban note (s178) and close s99 as duplicate per hygiene.
6. If any copy cannot be identified or the account route is
   unavailable, stop and report — do not probe codes or guess.

## Hypotheses checked

Run [VM] 2026-12-28, tracked files only, before this doc was
committed: 2855 tracked files, 16 files mentioning "gofile",
25 mentions, 0 Gofile URLs.

| # | Predicted | Measured [VM] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | 0 URLs/codes in tracked files | 0 URL-pattern matches in 2855 files | held | copy identifiers must come from Jon/session records; repo cannot drive deletion |
| H2 | mentions are process-only | 16 files / 25 mentions, all queue/gating/duplicate references; 0 inventory rows | held | no per-copy name/size/hash exists to audit against |
| H3 | count not derivable | plural "copies" only; no count/names/sizes | held | checklist step 1 (Jon-supplied list) is a hard prerequisite |
| H4 | restore-verified not documented | s98 documents [GH Actions] replacement route; no record these copies were restore-verified then superseded | held | s178 condition stays open until Jon confirms step 2 |

Not measured / not claimed: whether the copies still exist, their
count/size/expiry, account access, or deletion itself. This row's
deliverable is the dry-run inventory + checklist; the deletion
remains Jon-gated under s178, and retiring duplicate s99 is a
coordinator board action.
