#!/usr/bin/env python3
"""s731 stack-gen candidate identity gates [VM t1]: --vnni all modes gen_sha
6f9867799d6f pp128/gen128, f16 auto 4a9dee8c4031,
Paris both modes, vnni banner tensors>0 in auto.
Run under RATTLE_BTILE=on, =off and unset: all must PASS
(forced cap paths + auto dispatch, H2)."""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/stack-gen-s731/engine_stack_gen")
MODEL = os.path.expanduser(
    "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    HERE, "ids_pp128.txt")).read().split())
fails = []


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}",
          flush=True)
    if not cond:
        fails.append(label)


def run(args):
    return subprocess.run(
        ["taskset", "-c", "3", BIN, MODEL] + args,
        capture_output=True, text=True, timeout=900)


def gen_sha(r):
    ids = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    return hashlib.sha256(
        ",".join(ids).encode()).hexdigest()[:12], len(ids)


for mode in ["off", "auto", "prefill", "decode", "all"]:
    r = run(["--ids", IDS, "--gen", "128",
             "--vnni", mode])
    sha, n = gen_sha(r)
    banner = [ln for ln in r.stdout.splitlines()
              if ln.startswith("vnni ")]
    print(f"[{mode}] rc={r.returncode} sha={sha} n={n} "
          f"{banner}")
    gate(f"{mode} rc", r.returncode == 0)
    gate(f"{mode} gen_sha", sha == "6f9867799d6f", sha)
    if mode != "off":
        gate(f"{mode} tensors>0",
             bool(banner) and "tensors=0" not in banner[0],
             str(banner))
    r = run(["--vnni", mode])
    gate(f"{mode} Paris", "Paris" in r.stdout,
         r.stdout[-200:].replace("\n", " | "))

r = run(["--ids", IDS, "--gen", "128", "--kv", "f16",
         "--vnni", "auto"])
sha, n = gen_sha(r)
print(f"[f16 auto] rc={r.returncode} sha={sha} n={n}")
gate("f16 auto gen_sha", sha == "4a9dee8c4031", sha)

print("ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
