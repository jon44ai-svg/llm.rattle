#!/usr/bin/env python3
"""Overnight log + kanban sync summary (s101) — DRY-RUN, read-only.

Prints the block that would be posted on the 10-minute overnight
cadence (CLAUDE.md rule 6): board recount (shared last-line-wins
loader from kanban_status.py), doing/blocked attention list with
staleness, recent kanban events, merged PRs from git log, and
STATUS.md sections with a staleness flag vs HEAD.

Writes nothing, posts nothing, schedules nothing. Never edits
.kanban/ or STATUS.md; sha256 of those files is taken before and
after and asserted unchanged. Only subprocess calls are fixed-argv
read-only git queries. Output is deterministic (no wall clock):
"as of" is HEAD commit time / latest kanban event, so a diff
between two syncs means the repo changed.

Usage:
  tools/overnight_sync.py              # markdown sync block
  tools/overnight_sync.py --json       # same data as JSON
  tools/overnight_sync.py --events 5 --prs 10
  tools/overnight_sync.py --self-test  # fixture assertions
"""
import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kanban_status as kb  # noqa: E402

STALE_HOURS = 24
PR_RE = re.compile(r"Merge pull request #(\d+)")
STATUS_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}):(\d{2})")
GIT_READONLY = {"log", "status", "rev-parse", "branch"}


def git(repo, *args):
    assert args and args[0] in GIT_READONLY, args
    out = subprocess.run(["git", "-C", repo, *args],
                         capture_output=True, text=True)
    if out.returncode != 0:
        raise SystemExit(f"git {' '.join(args)}: {out.stderr.strip()}")
    return out.stdout


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ts(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def load_events(path):
    events = []
    if not os.path.exists(path):
        return events
    with open(path) as f:
        for line in f:
            if line.strip():
                events.append(json.loads(line))
    return events


def merged_prs(repo, limit):
    """(shown desc, gaps in observed range) from merge subjects."""
    subjects = git(repo, "log", "--merges", "-n", "500",
                   "--format=%s").splitlines()
    nums = sorted({int(m.group(1)) for s in subjects
                   for m in [PR_RE.search(s)] if m}, reverse=True)
    gaps = []
    if nums:
        seen = set(nums)
        gaps = [n for n in range(nums[-1], nums[0] + 1)
                if n not in seen]
    return nums[:limit], gaps, len(nums)


def status_sections(path):
    heads = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.startswith("## "):
                    heads.append(line[3:].strip())
    latest = None
    for h in heads:
        m = STATUS_DATE_RE.search(h)
        if m:
            # STATUS headings are IST (UTC+05:30) unless stated.
            ts = datetime.fromisoformat(
                f"{m.group(1)}T{m.group(2)}:{m.group(3)}:00+05:30")
            latest = max(latest, ts) if latest else ts
    return heads, latest


def collect(repo, n_events, n_prs):
    items_path = os.path.join(repo, ".kanban", "items.jsonl")
    events_path = os.path.join(repo, ".kanban", "events.jsonl")
    status_path = os.path.join(repo, "STATUS.md")
    watched = [p for p in (items_path, events_path, status_path)
               if os.path.exists(p)]
    before = {p: sha256(p) for p in watched}

    items, warnings = kb.load_items(items_path)
    counts, total = kb.counts(items)
    events = load_events(events_path)
    head = git(repo, "log", "-1", "--format=%h%x00%cI%x00%s")
    head_short, head_ts_s, head_subject = head.strip().split("\x00")
    head_ts = parse_ts(head_ts_s)
    branch = git(repo, "branch", "--show-current").strip() or "(detached)"
    dirty = [l for l in git(repo, "status", "--porcelain").splitlines()
             if l.strip()]
    prs, gaps, pr_total = merged_prs(repo, n_prs)
    heads, status_latest = status_sections(status_path)

    event_ts = [t for t in (parse_ts(e.get("ts")) for e in events) if t]
    as_of = max([t for t in event_ts + [head_ts] if t], default=None)

    def attention(status):
        rows = []
        for r in kb.select(items, status, None):
            upd = parse_ts(r.get("updated"))
            stale_h = None
            if upd and as_of:
                stale_h = round((as_of - upd).total_seconds() / 3600, 1)
            rows.append({
                "id": r.get("id"), "owner": r.get("owner"),
                "branch": r.get("branch"), "title": r.get("title"),
                "updated": r.get("updated"), "age_hours": stale_h,
                "stale": bool(stale_h is not None
                              and stale_h > STALE_HOURS)})
        return rows

    data = {
        "dry_run": True,
        "head": head_short, "branch": branch,
        "head_time": head_ts_s, "head_subject": head_subject,
        "dirty_files": len(dirty),
        "as_of": as_of.isoformat() if as_of else None,
        "counts": counts, "total": total,
        "rule7": kb.rule7_line(counts["todo"]),
        "warnings": warnings,
        "doing": attention("doing"), "blocked": attention("blocked"),
        "recent_events": events[-n_events:] if n_events else [],
        "event_counts": dict(collections.Counter(
            e.get("event") for e in events)),
        "merged_prs_shown": prs, "merged_prs_total": pr_total,
        "pr_gaps_in_range": gaps,
        "status_sections": heads,
        "status_latest": status_latest.isoformat()
        if status_latest else None,
        "status_predates_head": bool(status_latest and head_ts
                                     and status_latest < head_ts),
    }
    after = {p: sha256(p) for p in watched}
    assert before == after, "read-only violated: watched file changed"
    data["watched_sha256_unchanged"] = {
        os.path.relpath(p, repo): h[:12] for p, h in before.items()}
    return data


def render(d):
    c = d["counts"]
    lines = [
        "# Overnight sync (DRY-RUN — nothing written or posted)",
        "",
        f"- as of {d['as_of']} · HEAD `{d['head']}` on "
        f"`{d['branch']}` ({d['head_time']}): {d['head_subject']}",
        f"- working tree: {d['dirty_files']} dirty file(s)",
        f"- board: todo {c['todo']} · doing {c['doing']} · "
        f"blocked {c['blocked']} · done {c['done']} · "
        f"total {d['total']}",
        f"- {d['rule7']}",
    ]
    if d["warnings"]:
        lines.append(f"- board warnings: {len(d['warnings'])} "
                     f"(id reuse / unknown status; see kanban_status)")
    for label in ("doing", "blocked"):
        lines += ["", f"## {label} ({len(d[label])})"]
        for r in d[label]:
            stale = (f" **STALE {r['age_hours']}h**" if r["stale"]
                     else "")
            lines.append(f"- {r['id']} [{r['owner']}] "
                         f"{r['branch'] or '-'} — {r['title']}{stale}")
    lines += ["", f"## recent events (last {len(d['recent_events'])}; "
              f"totals {d['event_counts']})"]
    for e in d["recent_events"]:
        lines.append(f"- {e.get('ts')} {e.get('actor')} "
                     f"{e.get('event')} {e.get('id')}: "
                     f"{e.get('detail', '')}")
    prs = ", ".join(f"#{n}" for n in d["merged_prs_shown"]) or "none"
    lines += ["", "## merged PRs (git log --merges)",
              f"- latest {len(d['merged_prs_shown'])} of "
              f"{d['merged_prs_total']} observed: {prs}",
              f"- gaps in observed range: "
              f"{d['pr_gaps_in_range'] or 'none'}"]
    lines += ["", f"## STATUS.md ({len(d['status_sections'])} sections)"]
    lines += [f"- {h}" for h in d["status_sections"]]
    if d["status_predates_head"]:
        lines.append(f"- **STATUS predates HEAD** (latest section "
                     f"{d['status_latest']} < HEAD {d['head_time']})")
    lines += ["", "watched files sha256 unchanged: " + ", ".join(
        f"{p}={h}" for p, h in d["watched_sha256_unchanged"].items())]
    return "\n".join(lines) + "\n"


def self_test():
    import tempfile
    src = open(os.path.abspath(__file__)).read()
    imports = "\n".join(l for l in src.splitlines()
                        if re.match(r"(import|from)\s", l))
    for bad in ("urllib", "socket", "http", "requests"):
        assert bad not in imports, bad
    assert not re.search(r"open\([^)]*['\"][wa]", src), "write-mode open"
    with tempfile.TemporaryDirectory() as repo:
        os.makedirs(os.path.join(repo, ".kanban"))
        rows = [
            {"id": "s1", "n": 1, "title": "A", "status": "todo",
             "owner": "unassigned", "updated": "2026-12-28T02:00:00+02:00"},
            {"id": "s2", "n": 2, "title": "B", "status": "doing",
             "owner": "quill", "branch": "quill/s2",
             "updated": "2026-12-28T02:50:00+02:00"},
            {"id": "s3", "n": 3, "title": "C", "status": "blocked",
             "owner": "claude", "branch": "claude/c",
             "updated": "2026-12-26T23:00:00+02:00"},
            {"id": "s1", "n": 1, "title": "A", "status": "done",
             "owner": "quill", "updated": "2026-12-28T02:55:00+02:00"},
        ]
        with open(os.path.join(repo, ".kanban", "items.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rows) + "\n")
        with open(os.path.join(repo, ".kanban", "events.jsonl"), "w") as f:
            f.write(json.dumps({"ts": "2026-12-28T02:50:00+02:00",
                                "actor": "quill", "event": "claim",
                                "id": "s2", "detail": "x"}) + "\n")
        with open(os.path.join(repo, "STATUS.md"), "w") as f:
            f.write("# STATUS\n\n## 2026-12-28 06:00 IST fresh\nok\n")
        env = {**os.environ, "GIT_AUTHOR_NAME": "t",
               "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t",
               "GIT_AUTHOR_DATE": "2026-12-28T02:00:00+02:00",
               "GIT_COMMITTER_DATE": "2026-12-28T02:00:00+02:00"}
        def run(*a):
            subprocess.run(a, cwd=repo, env=env, check=True,
                           capture_output=True)
        run("git", "init", "-q", "-b", "main")
        run("git", "add", "-A")
        run("git", "commit", "-qm", "base")
        run("git", "checkout", "-qb", "feat")
        with open(os.path.join(repo, "x.txt"), "w") as f:
            f.write("x")
        run("git", "add", "-A")
        run("git", "commit", "-qm", "feat")
        run("git", "checkout", "-q", "main")
        run("git", "merge", "-q", "--no-ff", "feat", "-m",
            "Merge pull request #7 from x/feat")
        run("git", "checkout", "-qb", "feat2")
        with open(os.path.join(repo, "y.txt"), "w") as f:
            f.write("y")
        run("git", "add", "-A")
        run("git", "commit", "-qm", "feat2")
        run("git", "checkout", "-q", "main")
        run("git", "merge", "-q", "--no-ff", "feat2", "-m",
            "Merge pull request #5 from x/feat2")
        d1 = collect(repo, 5, 10)
        d2 = collect(repo, 5, 10)
        assert render(d1) == render(d2), "determinism"
        assert d1["counts"] == {"todo": 0, "doing": 1, "blocked": 1,
                                "done": 1}, d1["counts"]
        assert d1["merged_prs_shown"] == [7, 5], d1["merged_prs_shown"]
        assert d1["pr_gaps_in_range"] == [6], d1["pr_gaps_in_range"]
        assert d1["blocked"][0]["stale"] is True
        assert d1["doing"][0]["stale"] is False
        assert d1["status_predates_head"] is False
        assert "DRY-RUN" in render(d1)
    print("self-test ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--events", type=int, default=10)
    ap.add_argument("--prs", type=int, default=15)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return 0
    data = collect(os.path.abspath(a.repo), a.events, a.prs)
    print(json.dumps(data, indent=2) if a.json else render(data),
          end="" if not a.json else "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
