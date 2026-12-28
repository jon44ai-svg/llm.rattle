#!/usr/bin/env python3
"""s699 build prof + control binaries into /tmp/diet2-s709.
Adapted from engine-v20-residue/build.py; compiler per task brief."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..", "engine-v20-residue")
ROOT = os.environ.get("OPENRATTLE_ROOT", os.path.expanduser("~/workspace/openrattle-01736db1/rattle"))
BIN = os.environ.get("RATTLE_BIN", os.path.expanduser("~/workspace/tools/openrattle-ci-01736db1/one/rattle"))
OUT = os.environ.get("OUT", "/tmp/diet2-s709"); OBJ = os.path.join(OUT, "obj")
os.makedirs(OBJ, exist_ok=True)
LIB = "core,os,access,heap,global,alloc,std,mapped"
CRATES = [("core", f"{ROOT}/library/core/src/lib.rt", []),
    ("os", f"{ROOT}/library/os/src/lib.rt", ["core"]),
    ("access", f"{ROOT}/library/access/src/lib.rt", ["core", "os"]),
    ("heap", f"{ROOT}/library/heap/src/lib.rt", ["core", "access", "os"]),
    ("global", f"{ROOT}/library/global/src/lib.rt", ["core"]),
    ("alloc", f"{ROOT}/library/alloc/src/lib.rt", ["core", "global"]),
    ("std", f"{ROOT}/library/std/src/lib.rt",
     ["core", "access", "alloc", "global", "heap", "os"]),
    ("mapped", f"{ROOT}/library/mapped/src/lib.rt", ["core"])]
def run(*a):
    print("+", " ".join(a), flush=True); subprocess.run(a, check=True)
below = []
for name, root, deps in CRATES:
    opts = []
    for d in deps:
        opts += ["--interface", f"{OBJ}/{d}.interface",
                 "--codegen-interface", f"{OBJ}/{d}.codegen-interface"]
    for step in ["interface", "codegen-interface", "bodies"]:
        if not os.path.exists(f"{OBJ}/{name}.{step}"):
            run(BIN, step, "--library-crates", LIB, "--crate-name", name,
                "--output", f"{OBJ}/{name}.{step}", *opts, root)
    if not os.path.exists(f"{OBJ}/{name}.object"):
        run(BIN, "object", "-O3", "--library-crates", LIB,
            "--crate-name", name, "--output", f"{OBJ}/{name}.object",
            f"{OBJ}/{name}.bodies", *below)
    below.append(f"{OBJ}/{name}.bodies")
lib_objs = [f"{OBJ}/{n}.object" for n, _, _ in CRATES]
for variant, src, tus in [
        ("diet2", os.path.join(HERE, "engine_diet2.rt"),
         ["vnni_decode", "vnni_prefill"]),
        ("ctl", os.path.join(ENG, "engine.rt"),
         ["vnni_decode", "vnni_prefill"])]:
    name = f"engine_{variant}"
    opts = []
    for d in ["core", "std", "mapped"]:
        opts += ["--interface", f"{OBJ}/{d}.interface",
                 "--codegen-interface", f"{OBJ}/{d}.codegen-interface"]
    for step in ["interface", "codegen-interface", "bodies"]:
        run(BIN, step, "--library-crates", LIB, "--crate-name", name,
            "--output", f"{OBJ}/{name}.{step}", *opts, src)
    run(BIN, "object", "-O3", "--library-crates", LIB, "--crate-name", name,
        "--output", f"{OBJ}/{name}.object", f"{OBJ}/{name}.bodies", *below)
    objs = lib_objs + [f"{OBJ}/{name}.object"]
    run(BIN, "imports", "--crate-name", name, "--output",
        f"{OBJ}/imports_{variant}.o", *objs)
    tu_objs = []
    for tu in tus:
        src_c = os.path.join(HERE if tu.endswith("_prof") else ENG, tu + ".c")
        run("cc", "-O3", "-march=x86-64-v2", "-ffp-contract=off",
            "-Wall", "-Wextra", "-I", ENG, "-c", src_c,
            "-o", f"{OBJ}/{tu}.o")
        tu_objs.append(f"{OBJ}/{tu}.o")
    run("cc", f"{OBJ}/imports_{variant}.o", *tu_objs,
        "-o", f"{OBJ}/image_{variant}")
    run(BIN, "link", "--unproved", "--crate-name", name, "--output",
        os.path.join(OUT, name), "--image", f"{OBJ}/image_{variant}", *objs)
    print("built", name, os.path.getsize(os.path.join(OUT, name)))
