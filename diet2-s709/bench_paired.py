#!/usr/bin/env python3
"""s709 paired interleaved AB/BA diet2 vs shipped residue ctl +
A/A ctl/ctl arm, pp128/gen128 --vnni all [VM t1]. Identity
(gen_sha 6f9867799d6f) asserted every run before speed."""
import hashlib, json, os, re, statistics, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
M = os.environ.get("MODEL", os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf"))
IDS = ",".join(open(os.path.join(
    HERE, "..", "engine-v20-residue", "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "9"))
OUTD = os.environ.get("OUT", "/tmp/diet2-s709")
BIN = {"ctl": os.path.join(OUTD, "engine_ctl"),
       "diet2": os.path.join(OUTD, "engine_diet2"),
       "aa": os.path.join(OUTD, "engine_ctl")}
CPU = os.environ.get("CPU", "3")

def run(variant):
    r = subprocess.run(["taskset", "-c", CPU, BIN[variant], M,
                        "--ids", IDS, "--gen", "128",
                        "--vnni", "all"],
                       capture_output=True, text=True)
    gen = [int(x) for x in re.findall(r"^gen \d+ (\d+)$", r.stdout, re.M)]
    sha = hashlib.sha256(",".join(map(str, gen)).encode()).hexdigest()[:12]
    pp = re.search(r"prefill_tok_s=([\d.]+)", r.stdout)
    dec = re.search(r"decode_tok_s=([\d.]+)", r.stdout)
    assert r.returncode == 0 and sha == "6f9867799d6f", (variant, r.returncode, sha)
    return {"pp": float(pp.group(1)), "dec": float(dec.group(1)), "sha": sha}

rows = []
print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
for i in range(ROUNDS):
    order = ["ctl", "diet2", "aa"] if i % 2 == 0 else ["diet2", "aa", "ctl"]
    res = {}
    for v in order:
        res[v] = run(v)
        rows.append({"round": i, "variant": v, **res[v]})
    print(i, {v: (res[v]["pp"], res[v]["dec"]) for v in order},
          "diet2/ctl pp %.4f dec %.4f aa/ctl pp %.4f dec %.4f" % (
              res["diet2"]["pp"] / res["ctl"]["pp"],
              res["diet2"]["dec"] / res["ctl"]["dec"],
              res["aa"]["pp"] / res["ctl"]["pp"],
              res["aa"]["dec"] / res["ctl"]["dec"]),
          "load", open("/proc/loadavg").read().split()[0], flush=True)
print("loadavg", open("/proc/loadavg").read().strip())
json.dump(rows, open(os.path.join(HERE, "results.json"), "w"), indent=1)
for pair in [("diet2", "ctl"), ("aa", "ctl")]:
    for metric in ["pp", "dec"]:
        ratios = []
        for i in range(ROUNDS):
            a = next(r for r in rows if r["round"] == i and r["variant"] == pair[0])
            b = next(r for r in rows if r["round"] == i and r["variant"] == pair[1])
            ratios.append(a[metric] / b[metric])
        print(f"{pair[0]}/{pair[1]} {metric} median {statistics.median(ratios):.4f} "
              f"range {min(ratios):.4f}-{max(ratios):.4f} "
              f"wins {sum(1 for x in ratios if x > 1)}/{ROUNDS}")
for v in BIN:
    pp = [r["pp"] for r in rows if r["variant"] == v]
    dec = [r["dec"] for r in rows if r["variant"] == v]
    print(f"{v} absolutes (steal-affected if load>=2): pp med "
          f"{statistics.median(pp):.2f} dec med {statistics.median(dec):.2f}")
