#!/usr/bin/env python3
"""Board recount over .kanban/items.jsonl (last line per id wins).

Read-only: never writes .kanban. Replaces ad-hoc jq/awk recounts
for CLAUDE rule 7 (todo <= 10 -> refill) and the QUEUE-HYGIENE
section 3 gate ("recount script over items.jsonl, last-line-wins").

Usage:
  tools/kanban_status.py                 # counts + rule-7 line
  tools/kanban_status.py --todo          # todo rows, n-sorted
  tools/kanban_status.py --doing         # doing rows, n-sorted
  tools/kanban_status.py --blocked       # blocked rows, n-sorted
  tools/kanban_status.py --owner jewel   # filter the list output
  tools/kanban_status.py --json          # counts as JSON
  tools/kanban_status.py --self-test     # fixture assertions

Warnings go to stderr: an id whose title changes between lines
(id reused by a different task) and unknown status values (the
enum is todo|doing|blocked|done per CLAUDE.md).
"""
import argparse
import collections
import json
import sys

STATUSES = ("todo", "doing", "blocked", "done")
REFILL_AT = 10


def load_items(path):
    """Return (items, warnings); last line per id wins."""
    items, titles, warnings = {}, {}, []
    with open(path) as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{lineno}: bad JSON: {e}")
            rid = row.get("id")
            if rid is None:
                warnings.append(f"line {lineno}: row without id")
                continue
            if rid in titles and titles[rid] != row.get("title"):
                warnings.append(
                    f"{rid}: title changed {titles[rid]!r} -> "
                    f"{row.get('title')!r} (id reused?)")
            titles[rid] = row.get("title")
            if row.get("status") not in STATUSES:
                warnings.append(
                    f"{rid}: unknown status {row.get('status')!r}")
            items[rid] = row
    return items, warnings


def counts(items):
    c = collections.Counter(row.get("status") for row in items.values())
    return {s: c.get(s, 0) for s in STATUSES}, len(items)


def rule7_line(todo):
    if todo <= REFILL_AT:
        return (f"rule 7 FIRES: todo {todo} <= {REFILL_AT} -> refill to "
                f">= 100 todo before new work (append rows, push main)")
    return f"rule 7: todo {todo} > {REFILL_AT} -> no refill"


def fmt_row(row):
    return "\t".join(str(x) for x in (
        row.get("id"), row.get("n"), row.get("status"),
        row.get("owner"), row.get("branch") or "-",
        row.get("title")))


def select(items, status, owner):
    rows = [r for r in items.values()
            if (status is None or r.get("status") == status)
            and (owner is None or r.get("owner") == owner)]
    return sorted(rows, key=lambda r: (r.get("n") is None,
                                       r.get("n") or 0, r.get("id")))


def self_test():
    import tempfile
    rows = [
        {"id": "s1", "n": 1, "title": "A", "status": "todo"},
        {"id": "s2", "n": 2, "title": "B", "status": "todo"},
        {"id": "s1", "n": 1, "title": "A", "status": "doing",
         "owner": "y"},
        {"id": "s3", "n": 3, "title": "C", "status": "done"},
        {"id": "s2", "n": 2, "title": "B2", "status": "blocked"},
        {"id": "s4", "n": 4, "title": "D", "status": "weird"},
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
        f.flush()
        items, warnings = load_items(f.name)
    c, total = counts(items)
    assert total == 4, total
    assert c == {"todo": 0, "doing": 1, "blocked": 1, "done": 1}, c
    assert len(warnings) == 2, warnings  # title reuse + unknown status
    assert any("title changed" in w for w in warnings), warnings
    assert any("unknown status" in w for w in warnings), warnings
    assert items["s1"]["status"] == "doing", "last line wins"
    assert "FIRES" in rule7_line(10) and "FIRES" in rule7_line(1)
    assert "no refill" in rule7_line(11)
    todo = select(items, "todo", None)
    assert todo == [], todo
    doing = select(items, "doing", "y")
    assert [r["id"] for r in doing] == ["s1"], doing
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", default=".kanban/items.jsonl")
    ap.add_argument("--todo", action="store_true")
    ap.add_argument("--doing", action="store_true")
    ap.add_argument("--blocked", action="store_true")
    ap.add_argument("--owner", default=None)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    items, warnings = load_items(a.items)
    for w in warnings:
        print("warn: " + w, file=sys.stderr)
    c, total = counts(items)
    if a.json:
        print(json.dumps({"counts": c, "total": total,
                          "refill": c["todo"] <= REFILL_AT,
                          "warnings": len(warnings)}))
        return 0
    print("  ".join(f"{s} {c[s]}" for s in STATUSES) + f"  total {total}")
    print(rule7_line(c["todo"]))
    lists = [(a.todo, "todo"), (a.doing, "doing"),
             (a.blocked, "blocked")]
    for on, status in lists:
        if on:
            for r in select(items, status, a.owner):
                print(fmt_row(r))
    if not any(on for on, _ in lists) and a.owner:
        for r in select(items, None, a.owner):
            print(fmt_row(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
