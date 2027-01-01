#!/usr/bin/env python3
"""s853 reproducible release package prep. Prepare only:
publishing is Jon's decision. Deterministic tar: sorted names,
mtime/uid/gid zeroed, fixed mode; same inventory -> same sha256
regardless of checkout mtimes. Usage:
  release_prep.py build <checkout> <out.tar>   # from inventory
  release_prep.py verify <out.tar>             # sha + listing
  release_prep.py fixture <dir>                # synthetic tree"""
import hashlib, io, json, os, sys, tarfile

HERE = os.path.dirname(os.path.abspath(__file__))

def manifest():
    with open(os.path.join(HERE, "release-manifest.json")) as f:
        return json.load(f)

def build(root, out):
    m = manifest()
    with tarfile.open(out, "w", format=tarfile.PAX_FORMAT) as tar:
        for entry in sorted(m["files"], key=lambda e: e["path"]):
            p = os.path.join(root, entry["path"])
            data = open(p, "rb").read()
            if len(data) != entry["size"]:
                raise SystemExit(f"size mismatch {entry['path']}: "
                                 f"{len(data)} != {entry['size']}")
            info = tarfile.TarInfo(entry["path"])
            info.size, info.mtime, info.uid, info.gid = len(data), 0, 0, 0
            info.mode, info.uname, info.gname = 0o644, "", ""
            tar.addfile(info, io.BytesIO(data))
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"package {out} sha256={sha} files={len(m['files'])}")
    return sha

def fixture(root):
    # Synthetic checkout matching manifest sizes (zero bytes);
    # proves determinism mechanics, not real package content.
    for entry in manifest()["files"]:
        p = os.path.join(root, entry["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as f:
            f.write(b"\0" * entry["size"])
    print(f"fixture tree at {root}")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build(sys.argv[2], sys.argv[3])
    elif cmd == "fixture":
        fixture(sys.argv[2])
    elif cmd == "verify":
        data = open(sys.argv[2], "rb").read()
        print("sha256=" + hashlib.sha256(data).hexdigest())
        with tarfile.open(sys.argv[2]) as tar:
            for n in tar.getnames():
                print(n)
    else:
        raise SystemExit(f"unknown command {cmd!r} (build|fixture|verify)")
