#!/usr/bin/env python3
"""s751 paired interleaved AB/BA cand vs ctl, pp128/gen128
--vnni auto [VM t1]. gen_sha asserted every run. Bench flock;
loadavg recorded (paired median is the claim under contention)."""
import fcntl, hashlib, json, os, re, statistics, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
M = os.environ.get("MODEL", os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf"))
IDS = ",".join(open(os.path.join(
    HERE, "..", "engine-v20-residue", "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "9"))
OUTD = os.environ.get("OUT", "/tmp/repack-s751")
BIN = {"ctl": os.path.join(OUTD, "engine_ctl"),
       "cand": os.path.join(OUTD, "engine_cand")}
CPU = os.environ.get("CPU", "3")

def run(variant):
    r = subprocess.run(["taskset", "-c", CPU, BIN[variant], M,
                        "--ids", IDS, "--gen", "128", "--vnni", "auto"],
                       capture_output=True, text=True, timeout=900)
    gen = [int(x) for x in re.findall(r"^gen \d+ (\d+)$", r.stdout, re.M)]
    sha = hashlib.sha256(",".join(map(str, gen)).encode()).hexdigest()[:12]
    assert r.returncode == 0 and sha == "6f9867799d6f" and len(gen) == 128, \
        (variant, r.returncode, sha, len(gen))
    return {"pp": float(re.search(r"prefill_tok_s=([\d.]+)", r.stdout).group(1)),
            "dec": float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1)),
            "sha": sha}

lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
print("waiting for bench lock...", flush=True)
fcntl.flock(lock, fcntl.LOCK_EX)
print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
rows = []
for i in range(ROUNDS):
    order = ["ctl", "cand"] if i % 2 == 0 else ["cand", "ctl"]
    res = {}
    for v in order:
        res[v] = run(v)
        rows.append({"round": i, "variant": v, **res[v]})
    print(i, {v: (res[v]["pp"], res[v]["dec"]) for v in order},
          "cand/ctl pp %.4f dec %.4f" % (
              res["cand"]["pp"] / res["ctl"]["pp"],
              res["cand"]["dec"] / res["ctl"]["dec"]),
          "load", open("/proc/loadavg").read().split()[0], flush=True)
print("loadavg", open("/proc/loadavg").read().strip())
json.dump(rows, open(os.path.join(HERE, "results.json"), "w"), indent=1)
for metric in ["pp", "dec"]:
    ratios = []
    for i in range(ROUNDS):
        a = next(r for r in rows if r["round"] == i and r["variant"] == "cand")
        b = next(r for r in rows if r["round"] == i and r["variant"] == "ctl")
        ratios.append(a[metric] / b[metric])
    print(f"cand/ctl {metric} median {statistics.median(ratios):.4f} "
          f"range {min(ratios):.4f}-{max(ratios):.4f} "
          f"wins {sum(1 for x in ratios if x > 1)}/{ROUNDS} "
          f"ratios {[round(x, 4) for x in ratios]}")
for v in BIN:
    pp = [r["pp"] for r in rows if r["variant"] == v]
    dec = [r["dec"] for r in rows if r["variant"] == v]
    print(f"{v} absolutes (steal-affected if load>=2): pp med "
          f"{statistics.median(pp):.2f} dec med {statistics.median(dec):.2f}")
