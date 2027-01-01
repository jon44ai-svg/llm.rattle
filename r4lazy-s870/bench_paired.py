#!/usr/bin/env python3
"""s870 paired off/eager/lazy [VM EPYC-9D25 t1]: same binary,
pp128/gen256 --vnni auto, rotated arm order, gen_sha + RSS
stages asserted/logged every run, flock-serialized."""
import fcntl, hashlib, os, re, statistics, subprocess
BIN = os.environ.get("BIN", "/tmp/r4lazy-s870/engine_residue")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open("engine-v20-residue/ids_pp128.txt").read().split())
ROUNDS = int(os.environ.get("ROUNDS", "9"))
ARMS = ["off", "eager", "lazy"]
def run(arm):
    env = dict(os.environ)
    if arm == "eager": env["RATTLE_R4"] = "1"
    elif arm == "lazy": env["RATTLE_R4"] = "lazy"
    else: env.pop("RATTLE_R4", None)
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--ids", IDS,
                        "--gen", "256", "--vnni", "auto"],
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, (arm, r.stdout[-400:], r.stderr[-400:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids[:128]).encode()).hexdigest()[:12]
    assert sha == "6f9867799d6f" and len(ids) == 241, (arm, sha, len(ids))
    g = lambda k: float(re.search(k + r"=([\d.]+)", r.stdout).group(1))
    rss = {m.group(1): (int(m.group(2)), int(m.group(3))) for m in
           re.finditer(r"rss stage=(\w+) rss_kb=(\d+) hwm_kb=(\d+)", r.stdout)}
    d = dict(pp=g("prefill_tok_s"), dec=g("decode_tok_s"), load=g("load_s"),
             bytes=int(re.search(r"vnni mode=.*bytes=(\d+)", r.stdout).group(1)),
             rss_load=rss["after_load"][0], rss_pp=rss["after_prefill"][0],
             rss_end=rss["end"][0], hwm=rss["end"][1])
    print(f"  {arm} pp={d['pp']:.2f} dec={d['dec']:.2f} load={d['load']:.2f} "
          f"bytes={d['bytes']} rss_pp={d['rss_pp']} rss_end={d['rss_end']} "
          f"hwm={d['hwm']}", flush=True)
    return d
lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
print("waiting for bench lock...", flush=True); fcntl.flock(lock, fcntl.LOCK_EX)
print("loadavg before", open("/proc/loadavg").read().strip(), flush=True)
rows = []
for i in range(ROUNDS):
    order = ARMS[i % 3:] + ARMS[:i % 3]
    res = {a: run(a) for a in order}
    rows.append(res)
    print(f"round {i} lazy/off pp {res['lazy']['pp']/res['off']['pp']:.4f} "
          f"dec {res['lazy']['dec']/res['off']['dec']:.4f} "
          f"load {res['lazy']['load']/res['off']['load']:.4f} "
          f"eager/off dec {res['eager']['dec']/res['off']['dec']:.4f} "
          f"loadavg {open('/proc/loadavg').read().strip()}", flush=True)
for arm in ["lazy", "eager"]:
    for k in ["pp", "dec", "load", "rss_pp", "rss_end", "hwm"]:
        v = [r[arm][k] / r["off"][k] for r in rows]
        print(f"{arm}/off {k} paired median {statistics.median(v):.4f} "
              f"range {min(v):.4f}-{max(v):.4f} {[round(x,4) for x in v]}")
v = [r["lazy"]["rss_end"] / r["eager"]["rss_end"] for r in rows]
print(f"lazy/eager rss_end paired median {statistics.median(v):.4f}")
for arm in ARMS:
    print(arm, "med", {k: round(statistics.median([r[arm][k] for r in rows]), 2)
                       for k in ["pp", "dec", "load", "bytes", "rss_pp",
                                 "rss_end", "hwm"]})
