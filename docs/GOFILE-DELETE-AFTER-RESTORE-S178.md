# Gofile delete-after-restore checklist (s178) — dry-run only

Status: checklist + local dry-run validator only. **Nothing was
deleted, no Gofile page/API was contacted, and no download code,
token, link, or folder identifier is recorded in this repo.**
s178 is "Delete Gofile cache copies (s99) after restore verified";
s99 ≡ s178 (docs/QUEUE-HYGIENE.md, docs/CACHE-REEXPORT-S98.md).
Jon's overnight go-ahead for this row covers this dry-run prep;
the deletion itself still needs his explicit, separate approval
naming the copies, per every queue audit since 2026-12-27.

## Why a checklist, not a deletion

The copies are the public ~2.1 GB proved-build cache exports from
the 2026-12-26 Colab era (docs/archive/OVERNIGHT-2026-12-26.md:
"Gofile public cache copies still to delete (Jon approval)").
Deleting a public copy is irreversible from our side, and the
row title makes it conditional: *after restore verified*. The
failure mode to prevent is deleting the last restorable copy, or
deleting on the strength of an unverified restore, or leaking a
download/delete code into this public repo while preparing.
So the deliverable is a gate that answers READY / NOT READY from
redacted evidence, and structurally cannot delete anything.

## Hypotheses

Written before implementing/running the validator (CLAUDE.md
rule 12, Jon 2026-12-27/28). All checks are local [VM],
synthetic inventories only; no network, no deletion.

- H1 (no destructive surface): the tool contains no network,
  subprocess, or filesystem-deletion code path (no
  socket/urllib/http/requests/subprocess/os.remove/unlink/rmtree
  in source), and `--execute`/`--delete`/`--yes` are unknown
  flags (exit 2). Dry-run is structural, not a flag to flip.
  Pass = source scan + rejected-flag cases in `--self-test`.
- H2 (restore gate): READY requires all of: archive sha256
  verified on arrival, manifest `--verify` exact match
  (s98 tool), and a warm build from the restored cache
  (minutes, not the ~1904 s cold build [Colab 2-core]).
  Any one missing/false ⇒ NOT READY naming that blocker.
  Pass = synthetic inventories toggling each field.
- H3 (approval gate): READY additionally requires an explicit
  Jon deletion-approval record (date + scope naming the copy
  labels). A generic overnight go-ahead / dry-run approval
  does not satisfy it. Pass = missing/blank/wrong-scope
  approval ⇒ NOT READY.
- H4 (sole-copy / superseded gate): every listed copy must be
  marked superseded by a verified restored copy kept elsewhere,
  and no copy may be the sole remaining copy. A sole-copy or
  non-superseded entry ⇒ NOT READY. Duplicate labels ⇒ error.
  Pass = synthetic sole-copy, non-superseded, duplicate cases.
- H5 (no secret egress): inventory values that look like URLs,
  download/delete codes, or tokens are rejected (exit nonzero,
  value not echoed), so preparing the checklist cannot paste a
  live code into a terminal log or this public repo. Only
  opaque labels (e.g. `cache-copy-a`) are accepted.
  Pass = URL/token-shaped synthetic values rejected, not echoed.
- H6 (determinism + fail closed): same inventory ⇒ byte-identical
  report (sorted labels/blockers, no wall-clock field); missing
  file, malformed JSON, missing required fields, or an empty
  copy list exit nonzero / NOT READY and write nothing.
  Pass = repeat-run byte compare + negative cases.

## Checklist (live deletion; not executed for this row)

Preconditions — all must hold, else do not delete:

1. Restore verified, with evidence, not memory: archive/part
   sha256 match on arrival; `tools/cache_reexport_manifest.py
   --verify` exact path+size+sha256 match over the restored
   tree; warm build from that cache in minutes [label machine],
   green. (docs/CACHE-REEXPORT-S98.md step 6.)
2. A verified copy survives elsewhere (VM / [GH Actions] cache /
   Jon-approved destination) with its manifest + hashes kept in
   the session log — the Gofile copies are not the sole copy.
3. Inventory is redacted: opaque labels only in repo/chat;
   actual codes/links stay in Jon's hands / Secure Vault route,
   never pasted into this public repo.
4. Jon's explicit deletion approval naming those labels, given
   after seeing the dry-run report. Overnight/dry-run approval
   is not deletion approval.
5. Dry-run validator prints READY on that exact inventory.

Steps (only then, by whoever Jon approves, in his session):

1. Re-run the validator; confirm READY and label list unchanged.
2. Delete one copy first; confirm the restored/kept copy still
   verifies (`--verify`) before deleting the rest.
3. Delete remaining listed copies; record date + labels +
   approval reference in the session log (no codes/links).
4. Confirm each public link is dead from a logged-out check if
   Jon wants that evidence; update s178/s99 row with that note.
5. If any step fails mid-way: stop, keep remaining copies,
   report which labels are gone vs kept — partial deletion is
   a state to record, not to rush through.

Failure modes worth naming: deleting before warm-build proof
(H2), sole-copy deletion (H4), approval-scope drift — approving
"cleanup" in general vs these copies (H3), code leakage into
the public repo during prep (H5), and stale inventory (a copy
re-uploaded/replaced since the list was made — re-confirm
labels with Jon at step 1).

## Tool

`tools/gofile_delete_checklist_s178.py` — stdlib only, dry-run
by construction (no delete/network mode exists), reads a
redacted JSON inventory, prints READY/NOT READY + blockers,
`--self-test` for H1–H6. Exit 0 = READY, 1 = NOT READY or
rejected input, 2 = bad flags.

## Hypotheses checked

Run [VM] 2026-12-28, synthetic inventories only
(`python3 tools/gofile_delete_checklist_s178.py --self-test`,
exit 0, 23/23; plus CLI smoke in /tmp: all-false inventory ⇒
NOT READY with 6 blockers exit 1, all-true synthetic ⇒ READY
exit 0, `--delete` ⇒ exit 2). Hypotheses committed first
(`62f6172`) before the tool existed. First self-test run failed
H1 22/23: the source scan matched a banned word in the tool's
own docstring — fixed the wording, not the gate; rerun 23/23.

| # | Predicted | Measured [VM synthetic] | Verdict | What it changes |
|---|---|---|---|---|
| H1 | no destructive/network surface; execute flags unknown | source scan clean after docstring fix; `--execute/--delete/--yes` exit 2 | held | dry-run is structural; no flag flip can delete |
| H2 | each restore-evidence field gates READY | 4/4 fields false ⇒ NOT READY naming the field | held | "after restore verified" is now machine-checked, incl. warm build + kept copy |
| H3 | explicit scoped Jon approval required | missing/not-explicit/wrong-scope/no-date all block | held | overnight go-ahead cannot be mistaken for deletion approval |
| H4 | sole-copy/non-superseded block; duplicates error | all three behave as predicted | held | last-copy deletion is gated in the checklist, not by memory |
| H5 | URL/token/code-shaped values rejected, not echoed | 3/3 rejected; values absent from error text | held | prep cannot paste a live code into log/repo via this tool |
| H6 | deterministic; malformed fails closed | order-reversed inventory byte-identical; empty/missing/bad-schema rejected | held | report diff = inventory diff; no READY from bad input |

Current real state, honestly: **NOT READY** — no restore
evidence and no explicit deletion approval are recorded in
this repo, and the actual copy labels/codes are (correctly)
not in the repo either. Nothing was deleted or contacted.
s178's remaining live action needs Jon: confirm the copy
labels + restore evidence, give explicit scoped approval,
then the checklist steps above. Coordinator: keep s178 (and
duplicate s99) open/blocked on that, or close on this dry-run
prep with the live step re-filed — Jon's call, not assumed.
