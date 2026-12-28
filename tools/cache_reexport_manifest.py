#!/usr/bin/env python3
"""Cache re-export manifest (s98): dry-run only, by construction.

Builds a deterministic JSON manifest (relative path, size, sha256)
over cache roots such as the Bazel disk/repository caches, so what
*would* be exported after a green build can be audited before
anything is archived or moved. There is deliberately no upload,
network, or subprocess code path: moving the archive is a separate,
Jon-approved step (docs/CACHE-REEXPORT-S98.md). URL-shaped
arguments -- including any google.com subdomain (CLAUDE.md rule 9)
-- are rejected.

Secret-shaped files (.env*, *token*, *secret*, *credential*,
*.pem, *.key, id_rsa*, .netrc, cookie jars) and symlinks are
excluded and reported only as counts; excluded names never appear
in the manifest. Stdlib only.

Usage:
  cache_reexport_manifest.py [--out MANIFEST] [provenance flags]
      [--max-part-bytes N] ROOT...
  cache_reexport_manifest.py --verify MANIFEST ROOT...
  cache_reexport_manifest.py --self-test
"""
import argparse
import fnmatch
import hashlib
import json
import pathlib
import sys
import tempfile

SCHEMA = 1
SECRET_PATTERNS = (
    ".env*", "*token*", "*secret*", "*credential*", "*.pem", "*.key",
    "id_rsa*", "id_ed25519*", ".netrc", "*cookies*", "*.p12", "*.pfx",
)
SKIP_DIRS = {".git", "__pycache__"}
DEFAULT_MAX_PART = 1_900_000_000  # under common 2 GB per-file caps


def is_secret(name: str) -> bool:
    low = name.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in SECRET_PATTERNS)


def sha256_of(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(roots: list[pathlib.Path]) -> tuple[list[dict], dict]:
    files: list[dict] = []
    counts = {"secret_excluded": 0, "symlink_skipped": 0,
              "dir_skipped": 0, "other_skipped": 0}
    for idx, root in enumerate(roots):
        if not root.is_dir() or root.is_symlink():
            raise SystemExit(f"error: root is not a real directory: {root}")
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root).as_posix()
            if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
                if path.is_dir() and not path.is_symlink():
                    counts["dir_skipped"] += 1
                continue
            if path.is_symlink():
                counts["symlink_skipped"] += 1
                continue
            if path.is_dir():
                continue
            if not path.is_file():
                counts["other_skipped"] += 1
                continue
            if is_secret(path.name):
                counts["secret_excluded"] += 1
                continue
            files.append({"root": idx, "path": rel,
                          "size": path.stat().st_size,
                          "sha256": sha256_of(path)})
    files.sort(key=lambda f: (f["root"], f["path"]))
    return files, counts


def part_plan(files: list[dict], cap: int) -> list[dict]:
    parts: list[dict] = []
    cur: list[dict] = []
    cur_bytes = 0
    for f in files:
        if cur and cur_bytes + f["size"] > cap:
            parts.append({"files": len(cur), "bytes": cur_bytes,
                          "oversize_single": False})
            cur, cur_bytes = [], 0
        cur.append(f)
        cur_bytes += f["size"]
        if f["size"] > cap:  # alone in its part, flagged
            parts.append({"files": len(cur), "bytes": cur_bytes,
                          "oversize_single": True})
            cur, cur_bytes = [], 0
    if cur:
        parts.append({"files": len(cur), "bytes": cur_bytes,
                      "oversize_single": False})
    return parts


def build_manifest(roots, args) -> dict:
    files, counts = scan(roots)
    if not files:
        raise SystemExit("error: no includable files under roots "
                         "(empty or all excluded); refusing manifest")
    total = sum(f["size"] for f in files)
    return {
        "schema": SCHEMA,
        "kind": "cache-reexport-manifest",
        "dry_run": True,
        "label": args.label,
        "source_label": args.source_label,
        "build_ref": args.build_ref,
        "compiler_commit": args.compiler_commit,
        "green_evidence": args.green_evidence,
        "roots": [r.name for r in roots],
        "file_count": len(files),
        "total_bytes": total,
        "excluded_counts": counts,
        "max_part_bytes": args.max_part_bytes,
        "parts": part_plan(files, args.max_part_bytes),
        "files": files,
    }


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def verify(manifest_path: pathlib.Path, roots) -> int:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != SCHEMA:
        print("verify: unknown schema", file=sys.stderr)
        return 1
    files, _ = scan(roots)
    want = {(f["root"], f["path"]): (f["size"], f["sha256"])
            for f in manifest["files"]}
    got = {(f["root"], f["path"]): (f["size"], f["sha256"]) for f in files}
    problems = []
    for key in sorted(want.keys() | got.keys()):
        if key not in got:
            problems.append(f"missing {key}")
        elif key not in want:
            problems.append(f"extra {key}")
        elif want[key] != got[key]:
            problems.append(f"mismatch {key}")
    if problems:
        print("verify FAILED:\n  " + "\n  ".join(problems[:20]),
              file=sys.stderr)
        return 1
    print(f"verify OK: {len(files)} files, "
          f"{sum(f['size'] for f in files)} bytes, exact match")
    return 0


def reject_url(value: str) -> None:
    low = value.lower()
    if "://" in low or low.startswith(("google.com", "www.google.com")) \
            or ".google.com" in low:
        raise SystemExit(f"error: URL arguments are not accepted "
                         f"(dry-run only, no google.com): {value!r}")


def self_test() -> int:
    imports = [ln.split()[1].split(".")[0]
               for ln in pathlib.Path(__file__).read_text().splitlines()
               if ln.startswith(("import ", "from "))]
    for banned in ("socket", "urllib", "http", "subprocess", "requests"):
        assert banned not in imports, f"H3: banned import: {banned}"
    for bad in ("https://example.com/x", "https://colab.google.com/",
                "foo.google.com"):
        try:
            reject_url(bad)
        except SystemExit:
            pass
        else:
            raise AssertionError(f"H3: URL not rejected: {bad}")

    class Args:
        label = "self-test"
        source_label = "[VM]"
        build_ref = compiler_commit = green_evidence = None
        max_part_bytes = 100

    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td) / "bazel-disk-cache"
        (root / "sub").mkdir(parents=True)
        (root / "a.bin").write_bytes(b"a" * 60)
        (root / "sub" / "b.bin").write_bytes(b"b" * 60)
        (root / "big.bin").write_bytes(b"c" * 250)  # oversize vs cap
        secrets = [".env", "api_token.txt", "my-secret", "credentials.json",
                   "cert.pem", "key.key", "id_rsa", ".netrc"]
        for name in secrets:
            (root / name).write_text("planted")
        (root / "link.bin").symlink_to(root / "a.bin")

        m1 = build_manifest([root], Args())
        m2 = build_manifest([root], Args())
        assert manifest_bytes(m1) == manifest_bytes(m2), "H1 determinism"
        names = [f["path"] for f in m1["files"]]
        assert names == ["a.bin", "big.bin", "sub/b.bin"], names
        blob = manifest_bytes(m1).decode()
        for name in secrets:
            assert name not in blob, f"H2: excluded name leaked: {name}"
        assert m1["excluded_counts"]["secret_excluded"] == len(secrets)
        assert m1["excluded_counts"]["symlink_skipped"] == 1
        assert m1["total_bytes"] == 370, m1["total_bytes"]
        parts = m1["parts"]
        assert sum(p["bytes"] for p in parts) == 370
        assert all(p["bytes"] <= 100 or p["oversize_single"]
                   for p in parts), parts
        assert sum(p["oversize_single"] for p in parts) == 1

        mpath = pathlib.Path(td) / "manifest.json"
        mpath.write_bytes(manifest_bytes(m1))
        assert verify(mpath, [root]) == 0, "H6 round-trip"
        (root / "a.bin").write_bytes(b"a" * 59 + b"X")  # tamper 1 byte
        assert verify(mpath, [root]) == 1, "H5 tamper must fail"
        (root / "a.bin").write_bytes(b"a" * 60)
        (root / "extra.bin").write_bytes(b"e")
        assert verify(mpath, [root]) == 1, "H5 extra must fail"

        empty = pathlib.Path(td) / "empty"
        empty.mkdir()
        for roots in ([empty], [pathlib.Path(td) / "missing"]):
            try:
                build_manifest(roots, Args())
            except SystemExit:
                pass
            else:
                raise AssertionError("H5: empty/missing must fail closed")
    print("self-test OK: H1 determinism, H2 secret/symlink exclusion, "
          "H3 no-egress + URL rejection, H4 totals/part plan, "
          "H5 fail-closed, H6 verify round-trip [VM synthetic]")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="*", help="cache root directories")
    ap.add_argument("--out", help="manifest path (default: stdout)")
    ap.add_argument("--verify", metavar="MANIFEST",
                    help="verify roots against a manifest, then exit")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--label", default=None)
    ap.add_argument("--source-label", default=None,
                    help='machine label, e.g. "[Colab 2-core]"')
    ap.add_argument("--build-ref", default=None)
    ap.add_argument("--compiler-commit", default=None)
    ap.add_argument("--green-evidence", default=None)
    ap.add_argument("--max-part-bytes", type=int,
                    default=DEFAULT_MAX_PART)
    ap.add_argument("--dry-run", action="store_true",
                    help="accepted for explicitness; always dry-run")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    for value in [args.out, args.verify, *args.roots]:
        if value:
            reject_url(value)
    if not args.roots:
        ap.error("at least one cache root is required")
    roots = [pathlib.Path(r) for r in args.roots]
    if args.verify:
        return verify(pathlib.Path(args.verify), roots)
    manifest = build_manifest(roots, args)
    data = manifest_bytes(manifest)
    if args.out:
        pathlib.Path(args.out).write_bytes(data)
        dest = args.out
    else:
        sys.stdout.write(data.decode())
        dest = "stdout"
    print(f"dry-run manifest -> {dest}: {manifest['file_count']} files, "
          f"{manifest['total_bytes']} bytes, "
          f"{len(manifest['parts'])} part(s), "
          f"excluded={manifest['excluded_counts']}; nothing uploaded",
          file=sys.stderr)
    if not args.green_evidence:
        print("warning: no --green-evidence recorded; do not export a "
              "cache from an unverified build", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
