#!/usr/bin/env python3
"""s341: dry-run queue-hygiene prep. NEVER writes .kanban.

Prints the exact append-only lines s249 proposed (duplicates
s69/s99, stale s96-s104+s177) IF those rows are still
todo/unassigned; refuses (exit 1) if board drifted, so execution
after Jon's okay cannot silently retire changed rows.
Usage: queue_hygiene_prep.py [--items .kanban/items.jsonl]
"""
import argparse, collections, json, sys
RETIRE = {f"s{n}": "ARCHIVED: stale 2026-12-26 overnight ops (s249)"
          for n in range(96, 105)}
# s99 is inside s96-s104 AND a duplicate: 11 unique rows, not 12.
RETIRE["s69"] = "ARCHIVED: duplicate of s167 (s249)"
RETIRE["s99"] = "ARCHIVED: duplicate of s178 (s249); deletion still Jon-gated"
RETIRE["s177"] = "ARCHIVED: stale overnight ops (s249)"
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", default=".kanban/items.jsonl")
    a = ap.parse_args(); items = {}
    for line in open(a.items):
        if line.strip():
            d = json.loads(line); items[d["id"]] = d
    bad = [f"{i}:{items[i]['status']}/{items[i].get('owner')}" for i in RETIRE
           if i not in items or items[i]["status"] != "todo"
           or items[i].get("owner") != "unassigned"]
    if bad:
        print("REFUSE board drifted:", *bad); return 1
    for i, note in RETIRE.items():
        d = dict(items[i]); d.update(status="done", owner="jewel", note=note)
        print(json.dumps(d, ensure_ascii=False))
    c = collections.Counter(x["status"] for x in items.values())
    print(f"# dry-run only: {dict(c)} total={len(items)}; "
          f"executing would move todo {c['todo']}->{c['todo']-len(RETIRE)} "
          f"(done +{len(RETIRE)} ARCHIVED), Jon okay still required",
          file=sys.stderr)
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
