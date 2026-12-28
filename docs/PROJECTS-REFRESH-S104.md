# Projects Space refresh on state change (s104) — payload generator

Status: **repo-only payload, no Space edit.** Jon's standing rule
(2026-12-22): refresh the Projects and Experiments Space when
changes are made, not on a daily schedule. This row makes that
check mechanical: `tools/projects_refresh.py` builds the llm.rattle
entry payload from repo ground truth (`.kanban/items.jsonl`
last-line-wins, `STATUS.md`, HEAD) and fingerprints the
state-bearing fields, so "did state change since the last refresh?"
is a hash comparison, not a judgement call. It writes nothing,
posts nothing, and never touches the Space — the orchestrator
applies the payload when `refresh_needed` is true. Disjoint from
other wave11 rows: only this doc + `tools/projects_refresh.py`.

## Hypotheses

Written before implementing/running the tool (CLAUDE.md rule 12,
Jon 2026-12-27/28). All checks local [VM], read-only, no network,
no downloads.

- H1 (payload truth): at HEAD `2ddf8aa` the payload reports board
  todo 18 / doing 6 / blocked 6 / done 428 / total 458 (matching
  `tools/kanban_status.py`), shipped engine `engine-v19-kvauto`,
  default `--kv f32`, gen_sha `6f9867799d6f`, and the latest
  STATUS section (2026-12-28 01:35 IST decode2 candidate) —
  parsed from `STATUS.md`, not hard-coded. Pass = JSON fields
  equal those values + fixture parse in `--self-test`.
- H2 (change detection): fingerprint is over state fields only
  (counts, doing/blocked ids+owners, shipped engine/gen_sha,
  latest STATUS heading, HEAD sha) — two runs on unchanged repo
  give identical fingerprint and `--previous` self-check reports
  `refresh_needed: false`; a fixture with one row flipped
  todo->done changes the fingerprint, reports
  `refresh_needed: true`, and names the changed field(s).
  Pass = both directions in `--self-test` + live rerun equality.
- H3 (no clock noise): payload contains no wall-clock field;
  "as of" derives from HEAD commit time / latest kanban event, so
  reruns minutes apart are byte-identical (otherwise every check
  would look like a state change and force a pointless refresh).
  Pass = `cmp` of two live runs clean.
- H4 (read-only): a run leaves `.kanban/items.jsonl`,
  `.kanban/events.jsonl`, `STATUS.md` byte-identical (sha256
  before = after, asserted in-tool) and `git status` gains no
  entries beyond the new tool/doc. No write-mode `open`, no
  socket/urllib/http imports; subprocess only fixed-argv read-only
  `git` (`rev-parse`, `log -1`). Pass = hash equality + source
  scan in `--self-test`.
- H5 (staleness honesty): STATUS latest section (01:35 IST)
  predates HEAD (wave11 claims, ~02:53 IST), so payload flags
  `status_predates_head: true` instead of presenting STATUS as
  current — the refresh must not publish stale state as fresh.
  Pass = flag true live; fresh-heading fixture flag false.
- H6 (markdown parity): `--md` renders the same counts/engine/
  fingerprint as `--json` (one payload dict, two renderers), so
  the human paste and machine check cannot drift. Pass =
  `--self-test` asserts fingerprint + counts appear in both.

## Hypotheses checked

Run 2026-12-28 ~03:00 IST [VM] on `quill/s104` (hypotheses commit
`eb5f3a5`); `--self-test` green. Note: the hypotheses commit itself
moved HEAD `2ddf8aa` -> `eb5f3a5`, so the live fingerprint
(`5733c23d45834f89…`) is at `eb5f3a5` and will change again on the
tool commit/merge — by design, since HEAD is a state field; the
orchestrator regenerates at refresh time rather than reusing a
quoted fingerprint.

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | 18/6/6/428/458, kvauto/f32/`6f9867799d6f`, latest 01:35 section | exact; `kanban_status.py --json` identical counts; fixture parse exact | held |
| H2 | rerun fingerprint equal, self-check no-refresh; fixture flip refresh+fields | live `--previous` self: `refresh_needed false`, `changed_fields []`; fixture flip: true, changed incl. `counts`+`doing` | held |
| H3 | byte-identical reruns, no wall clock | `cmp` of two live JSON runs clean | held |
| H4 | watched files byte-identical, no write/network surface | in-tool sha256 assert + external `sha256sum -c` OK; source scan clean (after fixing scan matching its own literals, 3 iterations); only dirty file the new tool | held |
| H5 | `status_predates_head: true` live, false fresh fixture | true live (01:35 STATUS < HEAD), false in fresh fixture | held |
| H6 | md/json parity | md shows same counts/engine/fingerprint prefix; asserted in self-test | held |

Doing at payload time: s99/s104/s107/s109/s110/s114 (quill);
blocked s38/s42 (claude), s155/s175/s196/s209 (jewel, untouched).

## Usage (orchestrator, on state change)

```sh
python3 tools/projects_refresh.py > /tmp/projects-payload.json
python3 tools/projects_refresh.py --previous /tmp/projects-payload.prev.json
python3 tools/projects_refresh.py --md   # entry text to apply
```

Apply to the Projects Space only when `refresh_needed` is true
(or no previous payload exists); save the applied payload as the
next `--previous`. The tool never edits the Space, `.kanban/`, or
`STATUS.md`.
