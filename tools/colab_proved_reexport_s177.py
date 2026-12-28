#!/usr/bin/env python3
"""Colab proved-build cache re-export gate (s177): dry-run only.

Layer on top of the generic s98 manifest tool
(tools/cache_reexport_manifest.py, imported read-only): checks the
proved build was green for all five proved crates at the compiler
pins in .github/workflows/ci.yml, checks the three proved cache
roots (bazel-disk-cache, bazel-repo-cache, bazelisk) and a size
floor against near-empty poison caches, and emits a deterministic
re-export plan JSON with a CI-shaped cache key. There is no
upload/network/subprocess code path; moving the archive is a
separate Jon-approved live-session step
(docs/COLAB-PROVED-CACHE-REEXPORT-S177.md). URL-shaped arguments
are rejected; live Colab routes are only *.prod.r.colab.dev +
googleapis.com (CLAUDE.md rule 9). Stdlib only.

Usage:
  colab_proved_reexport_s177.py --evidence EVIDENCE.json
      [--out PLAN] [--synthetic] [--max-part-bytes N]
      BAZEL_DISK_CACHE BAZEL_REPO_CACHE BAZELISK
  colab_proved_reexport_s177.py --verify-plan PLAN ROOT ROOT ROOT
  colab_proved_reexport_s177.py --self-test
"""
import argparse
import fnmatch
import hashlib
import importlib.util
import json
import pathlib
import re
import sys
import tempfile

PROVED_CRATES = ("q4k-asm", "q4k-block", "q6k-block",
                 "matvec-proved", "matvec-q6-proved")
ROOT_NAMES = ("bazel-disk-cache", "bazel-repo-cache", "bazelisk")
SIZE_FLOOR = 500_000_000  # > ~210MB near-empty poison, << ~2.1GB real
SECRET_KEY_PATTERNS = ("*token*", "*secret*", "*credential*",
                       "*password*", "*cookie*")
REPO = pathlib.Path(__file__).resolve().parent.parent


def _load_s98():
    spec = importlib.util.spec_from_file_location(
        "cache_reexport_manifest", REPO / "tools" /
        "cache_reexport_manifest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s98 = _load_s98()


def fail(msg: str):
    raise SystemExit(f"error: {msg}")


def ci_pins(ci_path: pathlib.Path) -> tuple[str, str]:
    text = ci_path.read_text()
    commit = re.search(r"OPENRATTLE_COMMIT:\s*([0-9a-f]{40})", text)
    sha = re.search(r"COMPILER_SHA256:\s*([0-9a-f]{64})", text)
    if not commit or not sha:
        fail(f"compiler pins not found in {ci_path}")
    return commit.group(1), sha.group(1)


def check_evidence(ev: dict, pins: tuple[str, str]) -> None:
    if not isinstance(ev, dict):
        fail("evidence is not a JSON object")
    for key in ev:  # names only; values never echoed
        if any(fnmatch.fnmatch(key.lower(), p)
               for p in SECRET_KEY_PATTERNS):
            fail(f"evidence carries secret-shaped key: {key!r}")
    if ev.get("bazel_exit") != 0:
        fail(f"bazel_exit != 0: {ev.get('bazel_exit')!r} (not green)")
    passed = ev.get("checks_passed")
    if not isinstance(passed, list):
        fail("checks_passed missing/not a list")
    missing = [c for c in PROVED_CRATES if c not in passed]
    if missing:
        fail(f"proved crates not checked green: {missing}")
    if ev.get("compiler_commit") != pins[0]:
        fail("compiler_commit != ci.yml OPENRATTLE_COMMIT pin")
    if ev.get("compiler_sha256") != pins[1]:
        fail("compiler_sha256 != ci.yml COMPILER_SHA256 pin")
    jobs = ev.get("jobs")
    if not isinstance(jobs, int) or not 1 <= jobs <= 2:
        fail(f"jobs must be 1..2 for Colab 2-core proved: {jobs!r}")
    label = ev.get("source_label")
    if not isinstance(label, str) or not label.startswith("[Colab"):
        fail(f"source_label must start with '[Colab': {label!r}")
    for field in ("bazel_version", "repo_commit"):
        if not isinstance(ev.get(field), str) or not ev[field]:
            fail(f"{field} missing/empty in evidence")


def crates_hash(crates_dir: pathlib.Path) -> str:
    h = hashlib.sha256()
    for crate in PROVED_CRATES:
        base = crates_dir / crate
        if not base.is_dir():
            fail(f"proved crate dir missing: {base}")
        for path in sorted(base.rglob("*")):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(crates_dir).as_posix()
            h.update(rel.encode() + b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    return h.hexdigest()


def check_roots(roots: list[pathlib.Path]) -> None:
    if len(roots) != 3:
        fail(f"exactly 3 roots required, got {len(roots)}")
    names = tuple(r.name for r in roots)
    if names != ROOT_NAMES:
        fail(f"root basenames must be {ROOT_NAMES} in order, "
             f"got {names}")


class _ManifestArgs:
    def __init__(self, ev, max_part):
        self.label = "colab-proved-reexport-s177"
        self.source_label = ev["source_label"]
        self.build_ref = ev["repo_commit"]
        self.compiler_commit = ev["compiler_commit"]
        self.green_evidence = (
            f"BAZEL_EXIT:0 checks={','.join(PROVED_CRATES)}")
        self.max_part_bytes = max_part


def build_plan(ev, roots, crates_dir, ci_path, synthetic,
               max_part=s98.DEFAULT_MAX_PART) -> dict:
    for value in [str(r) for r in roots]:
        s98.reject_url(value)
    check_evidence(ev, ci_pins(ci_path))
    check_roots(roots)
    manifest = s98.build_manifest(roots, _ManifestArgs(ev, max_part))
    per_root = [sum(1 for f in manifest["files"] if f["root"] == i)
                for i in range(3)]
    if any(n == 0 for n in per_root):
        fail(f"each root needs >=1 includable file, got {per_root}")
    total = manifest["total_bytes"]
    if total < SIZE_FLOOR and not synthetic:
        fail(f"total {total} B below {SIZE_FLOOR} B floor "
             f"(near-empty poison guard); --synthetic is for "
             f"dry-runs only and is recorded in the plan")
    chash = crates_hash(crates_dir)
    return {
        "schema": 1,
        "kind": "colab-proved-cache-reexport-plan",
        "dry_run": True,
        "synthetic": bool(synthetic),
        "upload": "none",
        "source_label": ev["source_label"],
        "repo_commit": ev["repo_commit"],
        "compiler_commit": ev["compiler_commit"],
        "compiler_sha256": ev["compiler_sha256"],
        "bazel_version": ev["bazel_version"],
        "jobs": ev["jobs"],
        "proved_crates": list(PROVED_CRATES),
        "cache_key": f"bazel-v2-{ev['compiler_commit']}-{chash}",
        "crates_hash": chash,
        "roots": list(ROOT_NAMES),
        "files_per_root": per_root,
        "file_count": manifest["file_count"],
        "total_bytes": total,
        "size_floor_bytes": SIZE_FLOOR,
        "excluded_counts": manifest["excluded_counts"],
        "max_part_bytes": max_part,
        "parts": manifest["parts"],
        "manifest_sha256": hashlib.sha256(
            s98.manifest_bytes(manifest)).hexdigest(),
        "manifest": manifest,
        "next_steps": [
            "archive deterministically + sha256 archive/parts "
            "(s98 step 4); hashes to Jon, never committed codes",
            "move only to Jon-approved destination; live Colab "
            "traffic only via *.prod.r.colab.dev + googleapis.com",
            "verify restore (hashes, manifest --verify, warm "
            "build ~minutes [Colab 2-core]) before trusting it",
            "old copies: deletion needs Jon approval (s99/s178)",
        ],
    }


def plan_bytes(plan: dict) -> bytes:
    return (json.dumps(plan, indent=2, sort_keys=True) + "\n").encode()


def verify_plan(plan_path: pathlib.Path, roots) -> int:
    plan = json.loads(plan_path.read_text())
    if plan.get("kind") != "colab-proved-cache-reexport-plan":
        print("verify-plan: unknown kind", file=sys.stderr)
        return 1
    check_roots(roots)
    with tempfile.TemporaryDirectory() as td:
        mpath = pathlib.Path(td) / "manifest.json"
        mpath.write_bytes(s98.manifest_bytes(plan["manifest"]))
        if hashlib.sha256(mpath.read_bytes()).hexdigest() != \
                plan["manifest_sha256"]:
            print("verify-plan FAILED: manifest hash mismatch",
                  file=sys.stderr)
            return 1
        rc = s98.verify(mpath, roots)
    if rc == 0:
        print(f"verify-plan OK: cache_key={plan['cache_key']}")
    return rc


def _synthetic_tree(td: pathlib.Path) -> list[pathlib.Path]:
    roots = []
    sizes = (600, 300, 100)
    for name, size in zip(ROOT_NAMES, sizes):
        root = td / name
        (root / "cas").mkdir(parents=True)
        (root / "cas" / "blob.bin").write_bytes(b"x" * size)
        roots.append(root)
    return roots


def self_test() -> int:
    imports = [ln.split()[1].split(".")[0]
               for ln in pathlib.Path(__file__).read_text().splitlines()
               if ln.startswith(("import ", "from "))]
    for banned in ("socket", "urllib", "http", "subprocess",
                   "requests"):
        assert banned not in imports, f"H5: banned import {banned}"
    pins = ci_pins(REPO / ".github/workflows/ci.yml")
    good = {
        "bazel_exit": 0, "checks_passed": list(PROVED_CRATES),
        "compiler_commit": pins[0], "compiler_sha256": pins[1],
        "bazel_version": "9.3.1", "repo_commit": "0" * 40,
        "jobs": 2, "source_label": "[Colab 2-core]",
    }
    ci = REPO / ".github/workflows/ci.yml"
    crates = REPO / "crates"
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        roots = _synthetic_tree(td)

        def expect_fail(ev=None, rts=None, synthetic=True):
            try:
                build_plan(ev if ev is not None else good,
                           rts if rts is not None else roots,
                           crates, ci, synthetic)
            except SystemExit:
                return
            raise AssertionError("expected fail-closed")

        # H1 green gate
        expect_fail({**good, "bazel_exit": 1})
        expect_fail({**good, "checks_passed": list(PROVED_CRATES[:4])})
        expect_fail({**good, "jobs": 4})
        expect_fail({**good, "source_label": "[VM t1]"})
        # H2 pin gate (one-char drift)
        flip = lambda s: ("f" if s[0] != "f" else "0") + s[1:]
        expect_fail({**good, "compiler_commit": flip(pins[0])})
        expect_fail({**good, "compiler_sha256": flip(pins[1])})
        # H3 roots + floor
        expect_fail(rts=roots[:2])
        expect_fail(rts=[roots[1], roots[0], roots[2]])
        expect_fail(synthetic=False)  # 1000 B << floor
        plan = build_plan(good, roots, crates, ci, synthetic=True)
        assert plan["synthetic"] is True and plan["dry_run"] is True
        assert plan["total_bytes"] == 1000
        assert plan["files_per_root"] == [1, 1, 1]
        # H4 key + determinism + crate byte flip changes key
        plan2 = build_plan(good, roots, crates, ci, synthetic=True)
        assert plan_bytes(plan) == plan_bytes(plan2), "H4 determinism"
        assert plan["cache_key"] == \
            f"bazel-v2-{pins[0]}-{plan['crates_hash']}"
        fake_crates = td / "crates"
        for crate in PROVED_CRATES:
            (fake_crates / crate).mkdir(parents=True)
            (fake_crates / crate / "BUILD.bazel").write_text("x")
        k1 = crates_hash(fake_crates)
        (fake_crates / PROVED_CRATES[0] / "BUILD.bazel").write_text("y")
        assert crates_hash(fake_crates) != k1, "H4 crate flip"
        # H5 secret key + URL rejection, no egress fields
        expect_fail({**good, "api_token": "planted-value"})
        try:
            s98.reject_url("https://colab." + "google.com/")
        except SystemExit:
            pass
        else:
            raise AssertionError("H5: URL not rejected")
        blob = plan_bytes(plan).decode()
        assert "planted-value" not in blob
        assert plan["upload"] == "none"
        assert "*.prod.r.colab.dev" in blob
        assert "googleapis.com" in blob
        # H6 verify round-trip + tamper
        ppath = td / "plan.json"
        ppath.write_bytes(plan_bytes(plan))
        assert verify_plan(ppath, roots) == 0, "H6 round-trip"
        blob_path = roots[0] / "cas" / "blob.bin"
        blob_path.write_bytes(b"x" * 599 + b"X")
        assert verify_plan(ppath, roots) == 1, "H6 tamper must fail"
    print("self-test OK: H1 green gate, H2 pin gate, H3 roots+floor, "
          "H4 cache key/determinism, H5 no-egress/secret-key/URL "
          "rejection, H6 verify-plan round-trip [VM synthetic]")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="*", help="3 cache roots in order")
    ap.add_argument("--evidence", help="green-build evidence JSON")
    ap.add_argument("--out", help="plan path (default: stdout)")
    ap.add_argument("--synthetic", action="store_true",
                    help="dry-run below size floor; recorded in plan")
    ap.add_argument("--max-part-bytes", type=int,
                    default=s98.DEFAULT_MAX_PART)
    ap.add_argument("--crates-dir", default=str(REPO / "crates"))
    ap.add_argument("--ci", default=str(
        REPO / ".github/workflows/ci.yml"))
    ap.add_argument("--verify-plan", metavar="PLAN")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    roots = [pathlib.Path(r) for r in args.roots]
    if args.verify_plan:
        return verify_plan(pathlib.Path(args.verify_plan), roots)
    if not args.evidence:
        ap.error("--evidence required (or --self-test/--verify-plan)")
    s98.reject_url(args.evidence)
    ev = json.loads(pathlib.Path(args.evidence).read_text())
    plan = build_plan(ev, roots, pathlib.Path(args.crates_dir),
                      pathlib.Path(args.ci), args.synthetic,
                      args.max_part_bytes)
    data = plan_bytes(plan)
    if args.out:
        pathlib.Path(args.out).write_bytes(data)
        print(f"plan written: {args.out} cache_key="
              f"{plan['cache_key']} total={plan['total_bytes']} B "
              f"files={plan['file_count']} synthetic="
              f"{plan['synthetic']} dry_run=True upload=none")
    else:
        sys.stdout.write(data.decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
