#!/usr/bin/env python3
"""s873 gates [VM t1]: pp128/gen128 gen_sha 6f9867799d6f for off,
k2, k3 and --pld on (k default 3); Paris all arms; ids equal."""
import hashlib, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.environ.get("BIN", "/tmp/pld-s873/engine_pld")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
ARMS = {"off": ["--pld", "off"], "k1": ["--pld", "on", "--pld-k", "1"],
        "k2": ["--pld", "on", "--pld-k", "2"],
        "k3": ["--pld", "on", "--pld-k", "3"],
        "adapt": ["--pld", "on", "--pld-k", "adapt"],
        "default": ["--pld", "on"]}
fails, res = [], {}
def run(args):
    return subprocess.run(["taskset", "-c", "3", BIN, MODEL] + args,
                          capture_output=True, text=True, timeout=900)
for name, arm in ARMS.items():
    r = run(["--ids", IDS, "--gen", "128", "--vnni", "auto"] + arm)
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    res[name] = ids
    stats = [ln for ln in r.stdout.splitlines() if ln.startswith("pld k=")]
    print(f"[{name}] rc={r.returncode} sha={sha} n={len(ids)} "
          f"{stats[0] if stats else ''}")
    if r.returncode != 0 or sha != "6f9867799d6f":
        fails.append(name)
    r = run(arm + ["--gen", "32"])
    print(f"[{name} Paris] {'Paris' in r.stdout}")
    if "Paris" not in r.stdout:
        fails.append(name + "-paris")
if len({tuple(v) for v in res.values()}) != 1:
    fails.append("ids-differ")
print("ALL PASS" if not fails else f"FAILURES {fails}")
sys.exit(1 if fails else 0)
