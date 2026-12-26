# llm.rattle — agent coordination

Two agents work this repo: Quill (Muse, overnight fix loop + Colab proved builds)
and Claude Code (Jon's machine). The kanban Jon watches is a Muse Space;
`.kanban/` in this repo is the shared source of truth both agents write.

## Format (Beads/Gatewright-style JSONL)
- `.kanban/items.jsonl` — one subtask per line, current state:
  {"id":"s31","n":31,"title":"...","group":"Kernels (Todo)","status":"todo|doing|blocked|done","owner":"quill|claude|unassigned","branch":null,"note":null,"updated":"ISO8601"}
- `.kanban/events.jsonl` — append-only audit: {"ts":...,"actor":"quill|claude","event":"claim|progress|done|blocked","id":"s31","detail":"..."}
- `.gitattributes` sets merge=union on both, so parallel appends merge cleanly.
  For items.jsonl, last line per id wins when Quill syncs (append a new line
  for your task instead of editing in place if you hit a conflict).

## Rules
1. Claim before working: set owner + status=doing + branch, append claim event, commit+push.
2. Only edit rows you own. Quill owns s1-s30 (proof fixes) tonight; Claude Code
   picks from s31+ (kernels, loader, tokenizer, transformer, QA/bench).
3. Work on your own branch (claude/<topic>), merge to main when green.
4. Update your row + event on every status change; note = evidence (test count,
   bench number, log path), never just "done".
5. No weakened proof contracts, axioms, or holes to make builds pass.
6. Quill syncs .kanban -> Jon's kanban Space every 10 minutes until 07:00 IST
   2026-12-27, and writes its own updates back here.
