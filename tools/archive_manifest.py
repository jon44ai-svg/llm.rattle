#!/usr/bin/env python3
"""Archive manifest generator (dry-run only; moves nothing).

Per top-level dir verdict: keep / archive-candidate / blocked, from the
three-part safety check in CLAUDE rule 13: (1) mention-scan of text files
outside the dir, (2) open kanban rows naming the dir, (3) sys.path wiring
plus optional CodeGraph dependents evidence (--codegraph-evidence JSON:
{dir: [dependent, ...]}; produce it with CODEGRAPH_TELEMETRY=0).
Config (keep-list, scan set) lives in tools/archive_keep.json.
Output is deterministic: sorted, no timestamps.
"""
import argparse, collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive_checks import (dir_stats, kanban_hits, load_config,
                            mention_hits, top_dirs, verdict)

def build_manifest(root, config, codegraph, base_commit):
    names = top_dirs(root)
    mentions, syspath = mention_hits(root, config, set(names))
    kanban = kanban_hits(root, set(names))
    cap = config["mention_example_cap"]
    dirs = []
    for name in names:
        verdict_name, reasons = verdict(
            name, config, mentions, syspath, kanban, codegraph)
        dirs.append({"dir": name, "verdict": verdict_name,
                     "reasons": reasons, **dir_stats(root, name, config),
                     "mention_count": len(mentions.get(name, [])),
                     "mention_examples": mentions.get(name, [])[:cap],
                     "kanban_open_rows": sorted(kanban.get(name, [])),
                     "syspath_files": sorted(syspath.get(name, []))})
    counts = dict(sorted(collections.Counter(
        d["verdict"] for d in dirs).items()))
    return {"base_commit": base_commit, "verdict_counts": counts,
            "dirs": dirs}


def summary_markdown(manifest, notes=""):
    counts = manifest["verdict_counts"]
    lines = ["# Archive manifest (dry-run)", "",
             f"Base commit: `{manifest['base_commit']}`", "",
             "Verdicts: " + ", ".join(f"{k} {v}" for k, v in counts.items()),
             "", "## Archive candidates (no safety-check hits)", "",
             "| dir | files | lines |", "|---|---:|---:|"]
    for d in manifest["dirs"]:
        if d["verdict"] == "archive-candidate":
            lines.append(f"| {d['dir']} | {d['files']} | {d['lines']} |")
    lines += ["", "Blocked means a safety check hit; a slice may still move",
              "a blocked dir after updating pointers, naming it in the PR.", ""]
    if notes:
        lines += ["## Notes", "", notes.rstrip(), ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--keep", default="tools/archive_keep.json")
    parser.add_argument("--codegraph-evidence")
    parser.add_argument("--base-commit", default="unknown")
    parser.add_argument("--out-json")
    parser.add_argument("--out-md")
    parser.add_argument("--summary-notes", help="markdown file appended to summary")
    args = parser.parse_args(argv)
    codegraph = {}
    if args.codegraph_evidence:
        with open(args.codegraph_evidence) as f:
            codegraph = json.load(f)
    manifest = build_manifest(args.root, load_config(args.keep),
                              codegraph, args.base_commit)
    text = json.dumps(manifest, indent=1, sort_keys=True) + "\n"
    if args.out_json:
        with open(args.out_json, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    if args.out_md:
        notes = ""
        if args.summary_notes:
            with open(args.summary_notes) as f:
                notes = f.read()
        with open(args.out_md, "w") as f:
            f.write(summary_markdown(manifest, notes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
