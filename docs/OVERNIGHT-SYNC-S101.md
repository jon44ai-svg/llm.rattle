# Overnight log + kanban sync (s101) — dry-run tool

Status: **dry-run only.** `tools/overnight_sync.py` recounts the
board and summarizes merged PRs, recent kanban events, and
`STATUS.md`, then prints the sync block that *would* be posted on
the 10-minute overnight cadence (CLAUDE.md rule 6). It writes
nothing, posts nothing, schedules nothing, and never edits
`.kanban/` or `STATUS.md` — the live sync stays with the
orchestrator, which can paste/relay this output. This row's
deliverable is that the summary is one repeatable command instead
of ad-hoc recounts that drift between agents.

## Hypotheses

Written before implementing/running the script (CLAUDE.md rule 12,
Jon 2026-12-27/28). All checks local [VM], read-only, no network.

- H1 (recount parity): the tool's board counts at HEAD `67b6ad5`
  match the existing `tools/kanban_status.py` exactly — predicted
  todo 23 / doing 5 / blocked 6 / done 424 / total 458, rule 7
  not firing (23 > 10) — because both share the last-line-wins
  loader. Pass = identical counts from both CLIs on this repo,
  plus fixture counts in `--self-test`.
- H2 (read-only): a run leaves `.kanban/items.jsonl`,
  `.kanban/events.jsonl`, and `STATUS.md` byte-identical
  (sha256 before = after, asserted inside the tool and re-checked
  externally), and `git status` gains no new entries. The script
  contains no write-mode `open`, no socket/urllib/http imports,
  and its only subprocess calls are fixed-argv read-only `git`
  queries (`log`, `status --porcelain`, `rev-parse`, `branch`).
  Pass = hash equality + source scan in `--self-test`.
- H3 (PR summary): merged-PR numbers parsed from `git log
  --merges` subjects are deduplicated, sorted descending, latest
  predicted **#251** at HEAD `67b6ad5`, and gaps in the observed
  range are reported rather than hidden (predicted: at least one
  gap, e.g. a PR merged by squash/rebase or closed unmerged).
  Pass = output shows #251 first and a non-empty gap list, or the
  gap prediction is recorded as failed with the actual range.
- H4 (STATUS staleness): `STATUS.md` has 2 `## ` sections, latest
  headed 2026-12-28 01:35 IST, which predates HEAD's commit time
  (wave10 claims, ~02:45 IST) — so the tool flags STATUS as
  predating HEAD instead of presenting it as current. Pass =
  both headings listed + explicit stale flag on this repo;
  fixture with a fresh heading shows no flag.
- H5 (determinism): two runs on the same repo produce
  byte-identical output (no wall-clock field; "as of" comes from
  HEAD commit time and the latest kanban event). A 10-minute sync
  diff therefore means the repo changed, not the clock. Pass =
  `cmp` of two runs clean, and `--self-test` fixture equality.
- H6 (attention list): doing rows are exactly s99–s103 (quill,
  wave10 claims) and blocked rows s38/s42 (claude, updated
  2026-12-26) are flagged stale (>24 h before the latest event),
  while the jewel blocked rows s155/s175/s196/s209 are listed
  without being touched (hard gates tonight). Pass = output
  names all of these with owners; no row is edited (H2).

## Hypotheses checked

Run 2026-12-28 ~02:50 IST [VM] on `quill/s101` (hypotheses commit
`3795623` on top of wave10-claims `67b6ad5`); `--self-test` green.

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | todo 23/doing 5/blocked 6/done 424/total 458, rule 7 idle | identical from both `overnight_sync.py` and `kanban_status.py`; fixture counts exact | held |
| H2 | watched files byte-identical, no write/network surface | internal sha256 assert + external `sha256sum -c` OK on items/events/STATUS; import scan clean; only dirty file was the new tool itself | held |
| H3 | latest merged PR #251, ≥1 gap | latest 15 of 245 observed: #251…#238, #236; gaps in range [42, 144, 177, 219, 237] | held |
| H4 | 2 STATUS sections, stale flag | 00:52 + 01:35 IST sections listed, **STATUS predates HEAD** flagged; fresh-heading fixture unflagged | held |
| H5 | byte-identical reruns | `cmp` of two runs clean; fixture render equality asserted | held |
| H6 | doing s99–s103; s38/s42 stale; jewel blocked listed untouched | doing exactly s99–s103 [quill]; s38/s42 **STALE 27.6h**; s155/s175/s196/s209 listed, none edited | held |

Also surfaced, not predicted: 12 board warnings (id-reuse title
changes, e.g. s181/s182) — reported as a count in the sync block,
detail via `tools/kanban_status.py`. Event totals: 852 events
(claim 368, done 411, progress 27, note 24, …).

## Usage (orchestrator, every ~10 min overnight)

```sh
python3 tools/overnight_sync.py            # markdown block to relay
python3 tools/overnight_sync.py --json     # machine-readable
python3 tools/overnight_sync.py --events 5 --prs 10
```

The tool deliberately does not post, schedule, or edit
`.kanban/`/`STATUS.md`: the orchestrator owns the live sync and
any STATUS update; this only makes the summary reproducible and
diff-able between ticks.
