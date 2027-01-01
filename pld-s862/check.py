#!/usr/bin/env python3
"""s862 gates [VM t1]: flag-off gen_sha 6f9867799d6f pp128/gen128
(shipped identity), PLD-on ids == off ids, Paris both."""
import hashlib, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/pld-s862/engine_pld")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
fails = []
def run(args):
    return subprocess.run(["taskset", "-c", "3", BIN, MODEL] + args,
                          capture_output=True, text=True, timeout=900)
def gen_ids(r):
    return [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
res = {}
for mode in ["off", "on"]:
    r = run(["--ids", IDS, "--gen", "128", "--vnni", "auto", "--pld", mode])
    ids = gen_ids(r)
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    res[mode] = ids
    print(f"[pld {mode}] rc={r.returncode} sha={sha} n={len(ids)}")
    if r.returncode != 0 or sha != "6f9867799d6f":
        fails.append(mode)
    r = run(["--pld", mode, "--gen", "32"])
    print(f"[pld {mode} Paris] {'Paris' in r.stdout}")
    if "Paris" not in r.stdout:
        fails.append(mode + "-paris")
if res["off"] != res["on"]:
    fails.append("ids-differ")
print("ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
