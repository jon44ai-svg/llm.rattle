#!/usr/bin/env python3
"""s678 identity gates + s880 PLD gates [VM t1]: --vnni all modes
 gen_sha 6f9867799d6f pp128/gen128, f16 auto 4a9dee8c4031,
Paris both modes; PLD off/adapt/default-on/k1/k3 same sha,
Paris adapt (exact verify, flag default off)."""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/residue-combined/engine_residue")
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


# s880: PLD exactness (default off; --pld on = adaptive)
for name, arm in [("pld-off", ["--pld", "off"]),
                  ("pld-adapt", ["--pld", "on", "--pld-k", "adapt"]),
                  ("pld-default-on", ["--pld", "on"]),
                  ("pld-k1", ["--pld", "on", "--pld-k", "1"]),
                  ("pld-k3", ["--pld", "on", "--pld-k", "3"])]:
    r = run(["--ids", IDS, "--gen", "128", "--vnni", "auto"] + arm)
    sha, n = gen_sha(r)
    stats = [ln for ln in r.stdout.splitlines()
             if ln.startswith("pld k=")]
    print(f"[{name}] rc={r.returncode} sha={sha} n={n} "
          f"{stats[0] if stats else ''}")
    gate(f"{name} rc", r.returncode == 0)
    gate(f"{name} gen_sha", sha == "6f9867799d6f", sha)
    if name != "pld-off":
        gate(f"{name} stats", bool(stats), str(stats))
    if name == "pld-default-on":
        gate("pld-default-on is adapt",
             bool(stats) and "adapt=1" in stats[0], str(stats))
r = run(["--pld", "on", "--gen", "32"])
gate("pld-adapt Paris", "Paris" in r.stdout,
     r.stdout[-200:].replace("\n", " | "))

print("ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
