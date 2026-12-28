#!/usr/bin/env python3
"""Projects Space refresh payload for llm.rattle (s104), repo-only.

Builds the entry payload from repo ground truth (.kanban/items.jsonl
last-line-wins, STATUS.md, HEAD) and fingerprints the state-bearing
fields, so "refresh on state change" (Jon 2026-12-22) is a hash
comparison. Read-only: writes nothing, posts nothing, never touches
the Space; the orchestrator applies the payload when needed.

Usage:
  tools/projects_refresh.py                  # JSON payload
  tools/projects_refresh.py --md             # markdown entry
  tools/projects_refresh.py --previous old.json
      # adds refresh_needed + changed_fields vs a saved payload
  tools/projects_refresh.py --self-test      # fixture assertions
"""
import argparse
import collections
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

STATUSES = ("todo", "doing", "blocked", "done")
IST = timezone(timedelta(hours=2))  # Asia/Jerusalem, Dec (no DST)


def load_items(text):
    items = {}
    for line in text.splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("id") is not None:
                items[row["id"]] = row
    return items


def parse_status(text):
    headings = re.findall(r"^## (.+)$", text, re.M)
    engine = re.search(r"Shipped engine: `([^`]+)`", text)
    kv = re.search(r"default `--kv ([^`]+)`", text)
    sha = re.search(r"gen_sha `([0-9a-f]+)`", text)
    latest = headings[-1] if headings else None
    latest_dt = None
    if latest:
        m = re.match(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) IST", latest)
        if m:
            latest_dt = datetime.strptime(
                m.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=IST)
    return {
        "sections": headings,
        "latest_heading": latest,
        "latest_dt": latest_dt,
        "shipped_engine": engine.group(1) if engine else None,
        "kv_default": kv.group(1) if kv else None,
        "gen_sha": sha.group(1) if sha else None,
    }


def rows(items, status):
    sel = [r for r in items.values() if r.get("status") == status]
    sel.sort(key=lambda r: r.get("n", 0))
    return [{"id": r["id"], "title": r.get("title"),
             "owner": r.get("owner"), "branch": r.get("branch")}
            for r in sel]


def build_payload(items_text, status_text, head, head_time_iso,
                  latest_event_ts):
    items = load_items(items_text)
    st = parse_status(status_text)
    c = collections.Counter(r.get("status") for r in items.values())
    counts = {s: c.get(s, 0) for s in STATUSES}
    head_dt = datetime.fromisoformat(head_time_iso)
    predates = bool(st["latest_dt"] and st["latest_dt"] < head_dt)
    state = {
        "counts": counts,
        "total": len(items),
        "doing": rows(items, "doing"),
        "blocked": rows(items, "blocked"),
        "shipped_engine": st["shipped_engine"],
        "kv_default": st["kv_default"],
        "gen_sha": st["gen_sha"],
        "status_latest_heading": st["latest_heading"],
        "head": head,
    }
    canon = json.dumps(state, sort_keys=True, separators=(",", ":"))
    return {
        "project": "llm.rattle",
        "as_of_head_time": head_time_iso,
        "latest_kanban_event": latest_event_ts,
        "status_sections": st["sections"],
        "status_predates_head": predates,
        "state": state,
        "fingerprint": hashlib.sha256(canon.encode()).hexdigest(),
    }


def compare(payload, previous):
    prev_state = previous.get("state", {})
    changed = sorted(k for k in set(payload["state"]) | set(prev_state)
                     if payload["state"].get(k) != prev_state.get(k))
    return {
        "refresh_needed": payload["fingerprint"]
        != previous.get("fingerprint"),
        "changed_fields": changed,
        "previous_fingerprint": previous.get("fingerprint"),
    }


def render_md(p):
    s, c = p["state"], p["state"]["counts"]
    lines = [
        f"## {p['project']}",
        f"- Shipped: `{s['shipped_engine']}` (default --kv "
        f"{s['kv_default']}, gen_sha `{s['gen_sha']}`)",
        f"- Board: {c['done']} done / {c['doing']} doing / "
        f"{c['todo']} todo / {c['blocked']} blocked "
        f"(total {s['total']})",
        f"- Latest STATUS: {s['status_latest_heading']}"
        + (" **[predates HEAD]**" if p["status_predates_head"] else ""),
        "- Doing: " + (", ".join(
            f"{r['id']} ({r['owner']})" for r in s["doing"]) or "none"),
        "- Blocked: " + (", ".join(
            f"{r['id']} ({r['owner']})" for r in s["blocked"]) or "none"),
        f"- HEAD `{s['head'][:7]}` as of {p['as_of_head_time']}; "
        f"fingerprint `{p['fingerprint'][:16]}`",
    ]
    if "refresh_needed" in p:
        lines.append(f"- Refresh needed: {p['refresh_needed']}"
                     + (f" (changed: {', '.join(p['changed_fields'])})"
                        if p["changed_fields"] else ""))
    return "\n".join(lines) + "\n"


def git(*args):
    return subprocess.run(["git", *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def live_payload():
    watched = [".kanban/items.jsonl", ".kanban/events.jsonl",
               "STATUS.md"]
    before = {p: hashlib.sha256(open(p, "rb").read()).hexdigest()
              for p in watched}
    items_text = open(".kanban/items.jsonl").read()
    events = [l for l in open(".kanban/events.jsonl").read()
              .splitlines() if l.strip()]
    latest_event = json.loads(events[-1]).get("ts") if events else None
    payload = build_payload(
        items_text, open("STATUS.md").read(),
        git("rev-parse", "HEAD"),
        git("log", "-1", "--format=%cI"), latest_event)
    after = {p: hashlib.sha256(open(p, "rb").read()).hexdigest()
             for p in watched}
    assert before == after, "watched file changed during run"
    return payload


FIX_ITEMS = "\n".join(json.dumps(r) for r in [
    {"id": "s1", "n": 1, "title": "a", "status": "done",
     "owner": "quill", "branch": None},
    {"id": "s2", "n": 2, "title": "b", "status": "todo",
     "owner": "unassigned", "branch": None},
    {"id": "s2", "n": 2, "title": "b", "status": "doing",
     "owner": "quill", "branch": "quill/s2"},
]) + "\n"
FIX_STATUS = ("# STATUS\n\n## 2026-12-28 01:35 IST x\n"
              "- Shipped engine: `engine-v19-kvauto`, default "
              "`--kv f32`,\n  gen_sha `6f9867799d6f`, Paris.\n")


def self_test():
    p = build_payload(FIX_ITEMS, FIX_STATUS, "abc1234",
                      "2026-12-28T02:53:00+02:00", "2026-12-28T03:00+02")
    assert p["state"]["counts"] == {"todo": 0, "doing": 1,
                                    "blocked": 0, "done": 1}
    assert p["state"]["shipped_engine"] == "engine-v19-kvauto"
    assert p["state"]["kv_default"] == "f32"
    assert p["state"]["gen_sha"] == "6f9867799d6f"
    assert p["status_predates_head"] is True
    fresh = build_payload(FIX_ITEMS, FIX_STATUS, "abc1234",
                          "2026-12-28T01:00:00+02:00", None)
    assert fresh["status_predates_head"] is False
    same = compare(p, p)
    assert same == {"refresh_needed": False, "changed_fields": [],
                    "previous_fingerprint": p["fingerprint"]}
    flipped = build_payload(
        FIX_ITEMS + json.dumps(
            {"id": "s2", "n": 2, "title": "b", "status": "done",
             "owner": "quill", "branch": "quill/s2"}) + "\n",
        FIX_STATUS, "abc1234", "2026-12-28T02:53:00+02:00", None)
    diff = compare(flipped, p)
    assert diff["refresh_needed"] is True
    assert "counts" in diff["changed_fields"]
    assert "doing" in diff["changed_fields"]
    md = render_md(p)
    assert p["fingerprint"][:16] in md and "1 done" in md
    assert "engine-v19-kvauto" in md
    src = open(__file__).read()
    for bad in ("import " + m for m in ("socket", "urllib", "http")):
        assert bad not in src, f"network surface: {bad}"
    pat = "open" + chr(92) + chr(40) + "[^)]*," + chr(92) + "s*[" + chr(34) + chr(39) + "][wa]"
    assert not re.search(pat, src), "write-mode open found"
    print("self-test OK (counts/parse/staleness/change/md/scan)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    ap.add_argument("--previous")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    payload = live_payload()
    if a.previous:
        payload.update(compare(
            payload, json.load(open(a.previous))))
    sys.stdout.write(render_md(payload) if a.md else
                     json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
