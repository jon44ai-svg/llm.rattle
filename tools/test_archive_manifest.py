#!/usr/bin/env python3
"""Synthetic-fixture tests for archive_manifest verdict logic.

Run: python3 tools/test_archive_manifest.py
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive_manifest import build_manifest

CONFIG = {
    "keep_exact": {"shipped-thing": "shipped", "tools": "tooling",
                   ".kanban": "board"},
    "keep_prefixes": {"proof-": "proof surface"},
    "scan_extensions": [".md", ".py", ".jsonl"],
    "scan_exclude_dirs": [".git", ".kanban", "archive"],
    "scan_exclude_files": [],
    "mention_example_cap": 5,
}


def write(root, rel, text):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def fixture(root):
    write(root, "shipped-thing/engine.txt", "live\n")
    write(root, "proof-alpha/spec.txt", "proved\n")
    write(root, "lonely-exp/results.txt", "nobody mentions me\n")
    write(root, "mentioned-exp/results.txt", "see docs\n")
    write(root, "docs-note/README.md", "mentioned-exp was measured\n")
    write(root, "wired-exp/helper.py", "VALUE = 1\n")
    write(root, "tools/run.py",
          "import sys\nsys.path.insert(0, 'wired-exp')\n")
    write(root, "kanban-exp/results.txt", "open row names me\n")
    write(root, "done-exp/results.txt", "only a done row names me\n")
    rows = [
        {"id": "s1", "status": "todo", "title": "redo kanban-exp",
         "note": None, "branch": None},
        {"id": "s2", "status": "done", "title": "old done-exp run",
         "note": None, "branch": None},
        {"id": "s2", "status": "done", "title": "old done-exp run v2",
         "note": None, "branch": None},
    ]
    write(root, ".kanban/items.jsonl",
          "".join(json.dumps(r) + "\n" for r in rows))


def verdicts(manifest):
    return {d["dir"]: d["verdict"] for d in manifest["dirs"]}


def main():
    with tempfile.TemporaryDirectory() as root:
        fixture(root)
        manifest = build_manifest(root, CONFIG, {}, "test-base")
        got = verdicts(manifest)
        expected = {
            ".kanban": "keep",
            "docs-note": "archive-candidate",
            "done-exp": "archive-candidate",  # done-row history never blocks
            "kanban-exp": "blocked",
            "lonely-exp": "archive-candidate",
            "mentioned-exp": "blocked",
            "proof-alpha": "keep",
            "shipped-thing": "keep",
            "tools": "keep",
            "wired-exp": "blocked",
        }
        assert got == expected, f"verdicts differ:\n{got}\n{expected}"
        by_dir = {d["dir"]: d for d in manifest["dirs"]}
        assert by_dir["kanban-exp"]["kanban_open_rows"] == ["s1"]
        assert by_dir["wired-exp"]["syspath_files"] == ["tools/run.py"]
        assert by_dir["mentioned-exp"]["mention_examples"] == [
            "docs-note/README.md"]
        assert len(by_dir["lonely-exp"]["content_sha256"]) == 64
        again = build_manifest(root, CONFIG, {}, "test-base")
        assert again == manifest, "manifest not reproducible"
        with_codegraph = build_manifest(
            root, CONFIG, {"lonely-exp": ["tools/run.py"]}, "test-base")
        assert verdicts(with_codegraph)["lonely-exp"] == "blocked"
    print("test_archive_manifest: PASS (10 dirs, 3 checks, reproducible)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
