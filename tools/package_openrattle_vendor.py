#!/usr/bin/env python3
"""s743: package vendored OpenRattle release assets from local survivor
trees (upstream openrattleorg/rattle wiped empty 2027-01-01).

Deterministic tar.gz (sorted, mtime/uid/gid 0, gzip -n equivalent) so
sha256 pins in tools/fetch_openrattle.sh + pod scripts are reproducible:
  python3 tools/package_openrattle_vendor.py OUTDIR \
      ~/workspace/openrattle-01736db1 ~/workspace/openrattle-f7dca19
Writes openrattle-{01736db1,f7dca19}-library.tar.gz and
openrattle-f7dca19-proved.tar.gz, prints sha256 + sizes.
"""
import gzip
import hashlib
import io
import os
import sys
import tarfile

LIB_CRATES = ["core", "os", "access", "heap", "global", "alloc", "std",
              "mapped"]
PROVED_RATTLE_DIRS = ["antt", "bazel", "examples", "library", "logic",
                      "tests", "third_party", "tools",
                      "compiler/backend/refinement/model/source"]
PROVED_RATTLE_FILES = [".bazelrc", ".bazelversion", "BUILD.bazel",
                       "LICENSE", "MODULE.bazel", "MODULE.bazel.lock",
                       "NOTICE", "REPO.bazel"]
PROVED_ANTT_DIRS = ["crates", "kernels", "lib", "port", "third_party"]
PROVED_ANTT_FILES = ["Cargo.lock", "Cargo.toml", "LICENSE"]


def add_tree(tf, src_root, arc_root, rel, deref=False):
    """Add file/dir/symlink src_root/rel as arc_root/rel, sorted."""
    src = os.path.join(src_root, rel)
    arc = os.path.join(arc_root, rel) if arc_root else rel
    if os.path.islink(src) and not deref:
        info = tarfile.TarInfo(arc)
        info.type = tarfile.SYMTYPE
        info.linkname = os.readlink(src)
        info.mtime = 0
        tf.addfile(info)
        return
    if os.path.isfile(src):
        data = open(src, "rb").read()
        info = tarfile.TarInfo(arc)
        info.size = len(data)
        info.mtime = 0
        info.mode = 0o755 if os.access(src, os.X_OK) else 0o644
        tf.addfile(info, io.BytesIO(data))
        return
    for name in sorted(os.listdir(src)):
        if name in ("bazel-out", "bazel-bin", "bazel-testlogs",
                    "bazel-rattle", "target", "__pycache__"):
            continue
        add_tree(tf, src_root, arc_root, os.path.join(rel, name), deref)


def write_tar(out_path, entries, deref=False):
    """entries: list of (src_root, arc_root, rel). deref: store symlink
    target contents (library src links into library/third_party, which
    the library tarball does not carry)."""
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for src_root, arc_root, rel in entries:
            add_tree(tf, src_root, arc_root, rel, deref)
    with open(out_path, "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f,
                           mtime=0, compresslevel=9) as gz:
            gz.write(raw.getvalue())
    data = open(out_path, "rb").read()
    print(f"{hashlib.sha256(data).hexdigest()}  {len(data)}  "
          f"{os.path.basename(out_path)}")


def main():
    outdir, tree_017, tree_f7 = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    for pin, tree in (("01736db1", tree_017), ("f7dca19", tree_f7)):
        entries = [(tree, "", f"rattle/library/{c}/src")
                   for c in LIB_CRATES]
        entries += [(tree, "", "rattle/LICENSE"),
                    (tree, "", "rattle/NOTICE")]
        write_tar(os.path.join(
            outdir, f"openrattle-{pin}-library.tar.gz"), entries,
            deref=True)
    entries = [(tree_f7, "openrattle", f"rattle/{d}")
               for d in PROVED_RATTLE_DIRS]
    entries += [(tree_f7, "openrattle", f"rattle/{f}")
                for f in PROVED_RATTLE_FILES]
    entries += [(tree_f7, "openrattle", f"antt/{d}")
                for d in PROVED_ANTT_DIRS]
    entries += [(tree_f7, "openrattle", f"antt/{f}")
                for f in PROVED_ANTT_FILES]
    # logic/linux/table call_table repo rule needs x86-model beside
    # the workspace (proved dispatch failure 53059776559).
    entries += [(tree_f7, "openrattle", "x86-model")]
    write_tar(os.path.join(outdir, "openrattle-f7dca19-proved.tar.gz"),
              entries)


if __name__ == "__main__":
    main()
