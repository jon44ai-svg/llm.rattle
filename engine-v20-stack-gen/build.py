#!/usr/bin/env python3
"""s731 stack-gen candidate build (copy of s416): rattle bodies/object per crate, imports,
cc image with foreign decode+prefill TUs (-ffp-contract=off),
rattle link --image.
OUT default /tmp/stack-gen-s731; library objects cached there
(rebuilt only if missing; engine always rebuilt)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get(
    "OPENRATTLE_ROOT",
    os.path.expanduser("~/workspace/openrattle-01736db1/rattle"))
BIN = os.path.join(ROOT, "build/rattle")
OUT = os.environ.get("OUT", "/tmp/stack-gen-s731")
OBJ = os.path.join(OUT, "obj")
os.makedirs(OBJ, exist_ok=True)
LIB = "core,os,access,heap,global,alloc,std,mapped"
CRATES = [
    ("core", f"{ROOT}/library/core/src/lib.rt", []),
    ("os", f"{ROOT}/library/os/src/lib.rt", ["core"]),
    ("access", f"{ROOT}/library/access/src/lib.rt", ["core", "os"]),
    ("heap", f"{ROOT}/library/heap/src/lib.rt",
     ["core", "access", "os"]),
    ("global", f"{ROOT}/library/global/src/lib.rt", ["core"]),
    ("alloc", f"{ROOT}/library/alloc/src/lib.rt",
     ["core", "global"]),
    ("std", f"{ROOT}/library/std/src/lib.rt",
     ["core", "access", "alloc", "global", "heap", "os"]),
    ("mapped", f"{ROOT}/library/mapped/src/lib.rt", ["core"]),
    ("engine_stack_gen", os.path.join(HERE, "engine.rt"),
     ["core", "std", "mapped"]),
]


def run(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, check=True)


below = []
for name, root, deps in CRATES:
    is_engine = name == "engine_stack_gen"
    opts = []
    for d in deps:
        opts += ["--interface", f"{OBJ}/{d}.interface",
                 "--codegen-interface",
                 f"{OBJ}/{d}.codegen-interface"]
    for step in ["interface", "codegen-interface", "bodies"]:
        if not is_engine and os.path.exists(
                f"{OBJ}/{name}.{step}"):
            continue
        run(BIN, step, "--library-crates", LIB,
            "--crate-name", name,
            "--output", f"{OBJ}/{name}.{step}", *opts, root)
    if is_engine or not os.path.exists(f"{OBJ}/{name}.object"):
        run(BIN, "object", "-O3", "--library-crates", LIB,
            "--crate-name", name,
            "--output", f"{OBJ}/{name}.object",
            f"{OBJ}/{name}.bodies", *below)
    below.append(f"{OBJ}/{name}.bodies")

objs = [f"{OBJ}/{n}.object" for n, _, _ in CRATES]
run(BIN, "imports", "--crate-name", "engine_stack_gen",
    "--output", f"{OBJ}/imports.o", *objs)
btile = [f"-DBTILE_Q4={os.environ['BTILE_Q4']}"] if "BTILE_Q4" in os.environ else []
btile += [f"-DBTILE_Q6={os.environ['BTILE_Q6']}"] if "BTILE_Q6" in os.environ else []
for tu in ["vnni_decode", "vnni_prefill"]:
    run("cc", "-O3", "-march=x86-64-v2", *btile,
        "-ffp-contract=off", "-Wall", "-Wextra", "-c",
        os.path.join(HERE, f"{tu}.c"),
        "-o", f"{OBJ}/{tu}.o")
run("cc", f"{OBJ}/imports.o", f"{OBJ}/vnni_decode.o",
    f"{OBJ}/vnni_prefill.o", "-o", f"{OBJ}/image")
run(BIN, "link", "--unproved", "--crate-name",
    "engine_stack_gen", "--output",
    os.path.join(OUT, "engine_stack_gen"),
    "--image", f"{OBJ}/image", *objs)
print("built", os.path.join(OUT, "engine_stack_gen"),
      os.path.getsize(os.path.join(OUT, "engine_stack_gen")))
