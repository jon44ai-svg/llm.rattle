#!/usr/bin/env python3
"""s675 paired interleaved bench [VM t1]: candidate vs shipped
engine-v20-vnni, pp128/gen128 --vnni auto, AB/BA rounds.
Env: CAND, SHIP binaries; ROUNDS (default 7).
Prints per-round pp/dec ratios + medians; absolutes are
record-only under load (paired ratios are the claim)."""
import hashlib
import os
import re
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.environ.get("CAND", "/tmp/prefill-diet/engine_prefilldiet")
SHIP = os.environ.get("SHIP", "/tmp/vnni-shipped/engine_v20vnni")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "7"))
GEN = os.environ.get("GEN", "128")
REPEAT = int(os.environ.get("REPEAT", "1"))
IDS = ",".join([IDS] * REPEAT)


def run(binpath):
    r = subprocess.run(
        ["taskset", "-c", "3", binpath, MODEL, "--ids", IDS,
         "--gen", GEN, "--vnni", "auto"],
        capture_output=True, text=True, timeout=900)
    pp = float(re.search(r"prefill_tok_s=([\d.]+)", r.stdout).group(1))
    dec = float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1))
    load = float(re.search(r"load_s=([\d.]+)", r.stdout).group(1))
    ids = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    return pp, dec, load, sha


print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
rows = []
for i in range(ROUNDS):
    order = [("ship", SHIP), ("cand", CAND)] if i % 2 == 0 \
        else [("cand", CAND), ("ship", SHIP)]
    res = {name: run(b) for name, b in order}
    assert res["cand"][3] == res["ship"][3], res
    if GEN == "128" and REPEAT == 1:
        assert res["cand"][3] == "6f9867799d6f", res
    ppr = res["cand"][0] / res["ship"][0]
    decr = res["cand"][1] / res["ship"][1]
    rows.append((ppr, decr, res["ship"], res["cand"]))
    print(f"round {i} pp_ratio {ppr:.4f} dec_ratio {decr:.4f} "
          f"ship pp/dec {res['ship'][0]:.2f}/{res['ship'][1]:.2f} "
          f"cand pp/dec {res['cand'][0]:.2f}/{res['cand'][1]:.2f}",
          flush=True)
print("loadavg", open("/proc/loadavg").read().strip())
for j, name in [(0, "pp"), (1, "dec")]:
    v = [r[j] for r in rows]
    print(name, "median %.4f range %.4f-%.4f"
          % (statistics.median(v), min(v), max(v)))
print("ship med pp/dec %.2f/%.2f load %.2f" % (
    statistics.median([r[2][0] for r in rows]),
    statistics.median([r[2][1] for r in rows]),
    statistics.median([r[2][2] for r in rows])))
print("cand med pp/dec %.2f/%.2f load %.2f" % (
    statistics.median([r[3][0] for r in rows]),
    statistics.median([r[3][1] for r in rows]),
    statistics.median([r[3][2] for r in rows])))
