# Queue hygiene plan (s249, 2026-12-27)

Plan only — no `.kanban` rows were edited for this task. It executes
QUEUE-BATCH2 item 18 and the hygiene recommendations in QUEUE-AUDIT
(s195), refreshed against the board at `bdbc358`.

## Snapshot at `bdbc358`

245 tasks: **200 done / 26 todo / 12 doing / 7 blocked**
(550 item lines, last line per id wins; 374 events).
The 26 todo are unchanged since s195: **0 claimable** without a lane,
download, device, or stale scope. Headline todo count therefore
overstates available work; hygiene below makes the board read true
without deleting history (append-only: retire = append a new line).

## 1. Duplicates — retire one row each

| Rows | Action | Gate |
|---|---|---|
| s69 ≡ s167 (Qwen3-1.7B download) | Retire s69 (`ARCHIVED: duplicate of s167`), keep s167 as the download-gated row | Jon download authorisation still gates s167 itself |
| s99 ≡ s178 (delete Gofile cache copies) | Retire s99, keep s178 (its title carries the "after restore verified" condition) | **Deletion itself needs Jon's explicit approval** — hygiene only dedupes the row, it does not authorise deleting anything |

No exact duplicate titles exist; these are semantic duplicates
already identified in s195/s226.

## 2. Stale overnight ops — archive s96–s104, s177

s96–s104 are the 2026-12-26 overnight run's operating checklist
(Colab token refresh, keep-alive, stop runtime, 07:00 report,
Space refresh…); that run ended 2026-12-27 morning. s177
(proved-build cache re-export) is only live during a Colab proved
build. Archive all ten; fold the two still-useful procedures
(token refresh s96, cache re-export s98/s177) into the Colab
notebook README as a runbook first, so archiving loses no know-how.

## 3. Status lag — doing rows that are not doing

- **Merged but still `doing`** at this snapshot: s223 (PR #121),
  s241 (PR #119), s242 (PR #120), s243 (PR #117), s244 (PR #116),
  s245 (PR #118). Mark done with the PR as evidence note.
  (s240 was genuinely in flight at snapshot time.)
- **Risk-blocked but still `doing`**: s155, s175 — same
  execution-risk/Jo-go-ahead blocker already recorded as `blocked`
  on s196 and s209. Mark both blocked with that note so the four
  rows read consistently.
- **Stale claims, other lane**: s136, s140 (commandcode, claimed
  2026-12-27 01:34 IST, no update since). Do not edit — ping
  commandcode/Jon to confirm still active or release.
- **Overlap to resolve, not duplicate**: s42 (claude, blocked,
  RMSNorm proof/contract) vs s175 (jewel, RMSNorm contract).
  Whoever unblocks first should absorb the other row.

## 4. Blocked rows — keep, they are honest

s38/s42 (claude), s164–s166 (llama.cpp restore, pack ready in
LLAMA-RESTORE.md, download Jon-gated), s196/s209 (+ s155/s175
after §3). No action beyond §3; each names its unblock condition.

## 5. Format nits (fix opportunistically, not a sweep)

- Status enum is `todo|doing|blocked|done` (CLAUDE.md) — there is
  no `archived`. Interim convention: `done` + note prefixed
  `ARCHIVED:` + a `done` event saying why. That inflates the done
  count by ~12; adding a real `archived` status is cleaner but
  needs the kanban Space sync (Quill) to tolerate it first — Jon's
  call. Do not invent the value unilaterally.
- A few early events use free-text `event` values instead of
  `claim|progress|done|blocked`; leave history alone, use the
  enum for new events.
- 117 done rows have evidence notes without a PR number (mostly
  pre-afternoon work). Acceptable; new done rows should cite the PR.

## Execution (one kanban PR, after Jon okays §1/§5 choices)

1. Claim the unassigned rows being retired (owner=jewel) — rule:
   only edit rows you own.
2. Append retirement lines (s69, s99, s96–s104, s177), done lines
   (s223, s241–s245), blocked lines (s155, s175), each with an
   evidence note + matching event. Never edit/delete old lines.
3. Gate: recount script over `items.jsonl` (last-line-wins) shows
   todo 26 → 14 (s32 lane, s106–s111/s113–s115 Qwen-gated,
   s167/s168 download-gated, s178 Gofile, s179/s180 phone),
   doing contains only genuinely active rows, and every retired
   row's note names its successor or reason.
4. Refill rule (CLAUDE.md #7) then applies to *claimable* work:
   propose the next batch from QUEUE-BATCH2 tiers rather than
   padding todo back to a nominal 100 with gated rows.

## s341 prep refresh (2026-12-27, dry-run only, no rows edited)

Board now 332: **298 done / 26 todo / 2 doing / 6 blocked**; the
26 todo are exactly the s249 set (0 claimable ungated), doing is
only commandcode s136/s140, blocked s38/s42/s155/s175/s196/s209.
`tools/queue_hygiene_prep.py` prints the exact retirement lines
and refuses if any target row drifted from todo/unassigned.
Correction to §Execution gate: s99 is inside s96–s104, so unique
retirements are **11, todo 26 → 15** (not 14). Execution still
needs Jon's okay on §1/§5; Gofile deletion itself stays gated.
