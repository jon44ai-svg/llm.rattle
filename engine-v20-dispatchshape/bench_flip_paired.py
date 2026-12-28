#!/usr/bin/env python3
"""s676 P2-03: flip rate + paired candidate-auto vs shipped-auto.
[VM t1] taskset -c 3, serialized, load labelled per run.
Flip: 10 short auto runs (gen1) per binary, interleaved AB/BA;
flip = shipped decode_choice=portable / candidate not all-TU.
Paired: 7 rounds AB/BA pp128/gen128, ratio cand/ship pp+decode
from engine timing lines; records each run's dispatch choice."""
import hashlib, json, os, re, statistics, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.environ.get("CAND", os.path.expanduser("~/workspace/tmp-s676/engine_cand"))
SHIP = os.environ.get("SHIP", os.path.expanduser("~/workspace/tmp-s676/engine_shipped"))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
OUT = os.path.join(HERE, "results.json")

def load1():
    return float(open("/proc/loadavg").read().split()[0])

def run(binpath, args):
    t0 = time.time(); ld = load1()
    r = subprocess.run(["taskset", "-c", "3", binpath, MODEL] + args,
                       capture_output=True, text=True, timeout=900)
    o = r.stdout
    choice = None
    m = re.search(r"decode_choice=(\w+)", o)
    if m: choice = m.group(1)
    classes = re.findall(r"dispatch_class (\w+).*?ratio=([\d.]+) choice=(\w+)", o)
    bench_s = None
    m = re.search(r"bench_s=([\d.]+)", o)
    if m: bench_s = float(m.group(1))
    pp = dec = None
    m = re.search(r"prefill_tok_s=([\d.]+)", o)
    if m: pp = float(m.group(1))
    m = re.search(r"decode_tok_s=([\d.]+)", o)
    if m: dec = float(m.group(1))
    if pp is None:  # fall back: timing summary variants
        m = re.search(r"pp128.*?([\d.]+) tok/s", o)
        if m: pp = float(m.group(1))
    gen = [ln.split()[2] for ln in o.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12] if gen else None
    return {"rc": r.returncode, "choice": choice, "classes": classes,
            "bench_s": bench_s, "pp": pp, "dec": dec, "sha": sha,
            "ngen": len(gen), "load1": ld, "wall_s": round(time.time()-t0, 1),
            "tail": o.splitlines()[-6:]}

res = {"flip": {"ship": [], "cand": []}, "paired": []}
for i in range(10):
    order = [("ship", SHIP), ("cand", CAND)] if i % 2 == 0 else [("cand", CAND), ("ship", SHIP)]
    for name, b in order:
        r = run(b, ["--gen", "1", "--vnni", "auto"])
        res["flip"][name].append(r)
        print(f"flip {i} {name} choice={r['choice']} bench_s={r['bench_s']} "
              f"load1={r['load1']} wall={r['wall_s']}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)

for i in range(7):
    order = [("ship", SHIP), ("cand", CAND)] if i % 2 == 0 else [("cand", CAND), ("ship", SHIP)]
    pair = {}
    for name, b in order:
        r = run(b, ["--ids", IDS, "--gen", "128", "--vnni", "auto"])
        pair[name] = r
        print(f"paired {i} {name} choice={r['choice']} pp={r['pp']} dec={r['dec']} "
              f"sha={r['sha']} load1={r['load1']} wall={r['wall_s']}", flush=True)
    if pair["ship"]["pp"] and pair["cand"]["pp"]:
        pair["pp_ratio"] = pair["cand"]["pp"] / pair["ship"]["pp"]
        pair["dec_ratio"] = pair["cand"]["dec"] / pair["ship"]["dec"]
    res["paired"].append(pair)
    json.dump(res, open(OUT, "w"), indent=1)

sf = sum(1 for r in res["flip"]["ship"] if r["choice"] != "vnni")
cf = sum(1 for r in res["flip"]["cand"] if r["choice"] != "vnni")
print(f"FLIP ship {sf}/10 cand {cf}/10")
pr = [p["pp_ratio"] for p in res["paired"] if "pp_ratio" in p]
dr = [p["dec_ratio"] for p in res["paired"] if "dec_ratio" in p]
if pr:
    print(f"PAIRED pp median {statistics.median(pr):.4f} range {min(pr):.4f}-{max(pr):.4f}")
    print(f"PAIRED dec median {statistics.median(dr):.4f} range {min(dr):.4f}-{max(dr):.4f}")
json.dump(res, open(OUT, "w"), indent=1)
