#!/usr/bin/env python3
"""Gofile delete-after-restore checklist (s178): dry-run only.

Reads a REDACTED JSON inventory (opaque copy labels, restore
evidence booleans, Jon approval record) and prints READY /
NOT READY with blockers. There is deliberately no network or
deletion code path: deleting is a separate,
explicitly Jon-approved step in his session
(docs/GOFILE-DELETE-AFTER-RESTORE-S178.md). URL/code/token-shaped
values are rejected without being echoed, so prep cannot leak a
live code into a log or this public repo. Stdlib only.

Usage:
  gofile_delete_checklist_s178.py INVENTORY.json
  gofile_delete_checklist_s178.py --self-test
Exit: 0 READY, 1 NOT READY / rejected input, 2 bad flags.
"""
import argparse
import json
import pathlib
import re
import sys

SCHEMA = 1
LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
LONG_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-]{24,}")
FORBIDDEN_KEY_PARTS = ("url", "link", "token", "code", "password",
                       "secret", "credential", "cookie")
RESTORE_FIELDS = ("archive_sha256_verified", "manifest_verify_exact",
                  "warm_build_green", "kept_copy_elsewhere")


class Reject(Exception):
    pass


def scan_secrets(node, key=""):
    if any(p in key.lower() for p in FORBIDDEN_KEY_PARTS):
        raise Reject(f"forbidden field name: {key!r} "
                     "(labels/evidence only, no codes or links)")
    if isinstance(node, dict):
        for k, v in node.items():
            scan_secrets(v, k)
    elif isinstance(node, list):
        for v in node:
            scan_secrets(v, key)
    elif isinstance(node, str):
        low = node.lower()
        if ("://" in node or low.startswith("www.")
                or "bearer " in low or LONG_TOKEN_RE.search(node)):
            raise Reject("secret-shaped value rejected (not echoed); "
                         "use opaque labels only")


def evaluate(inv):
    """Return sorted blocker list; raise Reject on malformed input."""
    if not isinstance(inv, dict):
        raise Reject("inventory must be a JSON object")
    scan_secrets(inv)
    if inv.get("schema") != SCHEMA:
        raise Reject(f"schema must be {SCHEMA}")
    restore = inv.get("restore")
    if not isinstance(restore, dict):
        raise Reject("missing 'restore' object")
    for f in RESTORE_FIELDS:
        if not isinstance(restore.get(f), bool):
            raise Reject(f"restore.{f} must be true/false")
    copies = inv.get("copies")
    if not isinstance(copies, list) or not copies:
        raise Reject("'copies' must be a non-empty list")
    labels = []
    for c in copies:
        if not isinstance(c, dict):
            raise Reject("each copy must be an object")
        label = c.get("label")
        if not isinstance(label, str) or not LABEL_RE.match(label):
            raise Reject("copy label must be opaque [a-z0-9-], "
                         "2-41 chars")
        for f in ("superseded", "sole_copy"):
            if not isinstance(c.get(f), bool):
                raise Reject(f"copy {label}: {f} must be true/false")
        labels.append(label)
    if len(set(labels)) != len(labels):
        raise Reject("duplicate copy labels")

    blockers = []
    for f in RESTORE_FIELDS:
        if not restore[f]:
            blockers.append(f"restore not verified: {f} is false")
    for c in copies:
        if c["sole_copy"]:
            blockers.append(f"{c['label']}: sole remaining copy")
        if not c["superseded"]:
            blockers.append(f"{c['label']}: not superseded by a "
                            "verified kept copy")
    appr = inv.get("approval")
    if not isinstance(appr, dict) \
            or appr.get("explicit_deletion_approval") is not True:
        blockers.append("no explicit Jon deletion approval recorded "
                        "(overnight/dry-run go-ahead does not count)")
    else:
        if not DATE_RE.match(str(appr.get("date", ""))):
            blockers.append("approval date missing/not YYYY-MM-DD")
        scope = appr.get("scope_labels")
        if not isinstance(scope, list) \
                or not set(labels) <= set(scope):
            blockers.append("approval scope does not name every "
                            "copy label")
    return sorted(labels), sorted(blockers)


def report(inv):
    labels, blockers = evaluate(inv)
    lines = ["s178 gofile delete-after-restore: DRY-RUN ONLY "
             "(nothing deleted, nothing contacted)",
             f"copies: {', '.join(labels)}"]
    if blockers:
        lines.append("NOT READY")
        lines += [f"  blocker: {b}" for b in blockers]
    else:
        lines.append("READY (checklist gates pass; deletion still "
                     "happens only as the approved live step)")
    return "\n".join(lines) + "\n", 0 if not blockers else 1


def good_inventory():
    return {
        "schema": 1,
        "restore": {f: True for f in RESTORE_FIELDS},
        "approval": {"explicit_deletion_approval": True,
                     "date": "2026-12-28",
                     "scope_labels": ["cache-copy-a", "cache-copy-b"]},
        "copies": [
            {"label": "cache-copy-a", "superseded": True,
             "sole_copy": False},
            {"label": "cache-copy-b", "superseded": True,
             "sole_copy": False},
        ],
    }


def self_test():
    import copy
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    # H1: no destructive/network surface in this source.
    src = pathlib.Path(__file__).read_text()
    banned = ["sock" + "et", "url" + "lib", "requ" + "ests",
              "sub" + "process", "os." + "remove", "un" + "link",
              "rm" + "tree", "htt" + "p.client"]
    # Banned words may appear only inside the split literals above
    # (never assembled), so a plain substring scan must be clean.
    check("H1 source scan clean",
          not any(b in src for b in banned))
    for flag in ("--execute", "--delete", "--yes"):
        try:
            parse_args([flag])
            check(f"H1 {flag} rejected", False)
        except SystemExit as e:
            check(f"H1 {flag} rejected", e.code == 2)

    out, rc = report(good_inventory())
    check("baseline READY", rc == 0 and "READY" in out
          and "NOT READY" not in out)

    # H2: each restore field gates.
    for f in RESTORE_FIELDS:
        inv = good_inventory()
        inv["restore"][f] = False
        out, rc = report(inv)
        check(f"H2 {f}=false blocks", rc == 1 and f in out)

    # H3: approval gates.
    for name, appr in [
            ("missing", None),
            ("not explicit", {"explicit_deletion_approval": False,
                              "date": "2026-12-28",
                              "scope_labels": ["cache-copy-a",
                                               "cache-copy-b"]}),
            ("wrong scope", {"explicit_deletion_approval": True,
                             "date": "2026-12-28",
                             "scope_labels": ["cache-copy-a"]}),
            ("no date", {"explicit_deletion_approval": True,
                         "scope_labels": ["cache-copy-a",
                                          "cache-copy-b"]})]:
        inv = good_inventory()
        inv["approval"] = appr
        out, rc = report(inv)
        check(f"H3 approval {name} blocks", rc == 1)

    # H4: sole-copy / non-superseded / duplicates.
    inv = good_inventory()
    inv["copies"][0]["sole_copy"] = True
    check("H4 sole-copy blocks", report(inv)[1] == 1)
    inv = good_inventory()
    inv["copies"][1]["superseded"] = False
    check("H4 non-superseded blocks", report(inv)[1] == 1)
    inv = good_inventory()
    inv["copies"][1]["label"] = "cache-copy-a"
    try:
        report(inv)
        check("H4 duplicate labels rejected", False)
    except Reject:
        check("H4 duplicate labels rejected", True)

    # H5: secret-shaped values rejected, never echoed.
    for name, mutate in [
            ("url value", lambda i: i["copies"][0].update(
                label="https://example.invalid/x")),
            ("long token", lambda i: i.update(
                note="A" * 32)),
            ("forbidden key", lambda i: i["copies"][0].update(
                download_code="abc"))]:
        inv = good_inventory()
        mutate(inv)
        try:
            report(inv)
            check(f"H5 {name} rejected", False)
        except Reject as e:
            check(f"H5 {name} rejected, not echoed",
                  "example.invalid" not in str(e)
                  and "A" * 32 not in str(e))

    # H6: determinism + fail closed.
    a, _ = report(good_inventory())
    inv = good_inventory()
    inv["copies"].reverse()
    b, _ = report(inv)
    check("H6 deterministic (order-independent)", a == b)
    for name, bad in [("empty copies", {"schema": 1,
                                        "restore": {f: True for f in RESTORE_FIELDS},
                                        "copies": []}),
                      ("missing restore", {"schema": 1, "copies": []}),
                      ("bad schema", {"schema": 99})]:
        try:
            report(copy.deepcopy(bad))
            check(f"H6 {name} rejected", False)
        except Reject:
            check(f"H6 {name} rejected", True)

    failed = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {n}")
    print(f"self-test: {len(checks) - len(failed)}/{len(checks)} "
          "checks pass [VM synthetic]")
    return 1 if failed else 0


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("inventory", nargs="?",
                   help="redacted JSON inventory (labels only)")
    p.add_argument("--self-test", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.inventory:
        print("error: inventory path required (or --self-test)",
              file=sys.stderr)
        return 2
    if "://" in args.inventory:
        print("error: URL arguments rejected; local file only",
              file=sys.stderr)
        return 1
    try:
        inv = json.loads(pathlib.Path(args.inventory).read_text())
        out, rc = report(inv)
    except (OSError, json.JSONDecodeError) as e:
        print(f"error: cannot read inventory ({type(e).__name__})",
              file=sys.stderr)
        return 1
    except Reject as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    sys.stdout.write(out)
    return rc


if __name__ == "__main__":
    sys.exit(main())
