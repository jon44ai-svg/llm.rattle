#!/usr/bin/env python3
"""s848 paired flag on/off [VM EPYC-9D25 t1]: same binary,
RATTLE_R4=1 vs unset, pp128/gen128 --vnni auto, AB/BA rounds,
gen_sha asserted every run, flock-serialized, loadavg logged."""
import fcntl, hashlib, os, re, statistics, subprocess, sys
BIN = os.environ.get("BIN", "/tmp/r4int-s848/engine_residue")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open("engine-v20-residue/ids_pp128.txt").read().split())
ROUNDS = int(os.environ.get("ROUNDS", "9"))
GEN = os.environ.get("GEN", "128")
def run(arm):
    env = dict(os.environ)
    if arm == "r4": env["RATTLE_R4"] = "1"
    else: env.pop("RATTLE_R4", None)
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--ids", IDS,
                        "--gen", GEN, "--vnni", "auto"],
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, (arm, r.stdout[-400:], r.stderr[-400:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids[:128]).encode()).hexdigest()[:12]
    assert sha == "6f9867799d6f" and len(ids) >= 128, (arm, sha, len(ids))
    g = lambda k: float(re.search(k + r"=([\d.]+)", r.stdout).group(1))
    pp, dec, load = g("prefill_tok_s"), g("decode_tok_s"), g("load_s")
    print(f"  {arm} pp={pp:.2f} dec={dec:.2f} load_s={load:.2f} sha={sha}", flush=True)
    return pp, dec, load
lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
print("waiting for bench lock...", flush=True); fcntl.flock(lock, fcntl.LOCK_EX)
print("loadavg before", open("/proc/loadavg").read().strip(), flush=True)
rows = []
for i in range(ROUNDS):
    order = ["off", "r4"] if i % 2 == 0 else ["r4", "off"]
    res = {a: run(a) for a in order}
    rows.append((res["r4"][0]/res["off"][0], res["r4"][1]/res["off"][1],
                 res["r4"][2]/res["off"][2], res["off"], res["r4"]))
    print(f"round {i} pp {rows[-1][0]:.4f} dec {rows[-1][1]:.4f} "
          f"load {rows[-1][2]:.4f} loadavg {open('/proc/loadavg').read().strip()}", flush=True)
for j, name in [(0, "pp"), (1, "dec"), (2, "load_s")]:
    v = [r[j] for r in rows]
    print(f"{name} paired median {statistics.median(v):.4f} range "
          f"{min(v):.4f}-{max(v):.4f} ratios {[round(x,4) for x in v]}")
for arm, idx in [("off", 3), ("r4", 4)]:
    print(arm, "med pp %.2f dec %.2f load_s %.2f" % tuple(
        statistics.median([r[idx][k] for r in rows]) for k in range(3)))
