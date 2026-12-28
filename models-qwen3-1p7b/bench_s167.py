#!/usr/bin/env python3
"""s167 interleaved bench [VM t1]: shipped engine-v20-vnni
(--vnni auto, ids_pp128/gen128) vs ggml llama-bench b13368
(-p128 -n128 -t1 -ngl0), same session, AB/BA rounds.
Caller holds flock /tmp/llm-rattle-bench.lock and checks
MemAvailable>2.5GiB before starting. Engine pinned
taskset -c 3 (gate convention); ggml also taskset -c 3.
Outputs raw lines + medians + paired ratios."""
import subprocess, os, re, statistics, sys, hashlib, json

BIN = os.environ.get("BIN", "/tmp/s167-vnni/engine_v20vnni")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-1.7B-Q4_K_M.gguf")
GGML = os.path.expanduser(
    "~/workspace/llm-test-vm/llama-b13368/llama-b13368/llama-bench")
HERE = os.path.dirname(os.path.abspath(__file__))
IDS = ",".join(open(os.path.join(
    HERE, "..", "engine-v20-vnni", "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "5"))

def mem_avail_gib():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1]) / 1048576
    return 0

def run_engine():
    r = subprocess.run(
        ["taskset", "-c", "3", BIN, MODEL, "--ids", IDS,
         "--gen", "128", "--vnni", "auto"],
        capture_output=True, text=True, timeout=1800)
    pp = re.search(r"prefill_tok_s=([\d.]+)", r.stdout)
    dec = re.search(r"decode_tok_s=([\d.]+)", r.stdout)
    load = re.search(r"load_s=([\d.]+)", r.stdout)
    ids = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    banner = [ln for ln in r.stdout.splitlines()
              if ln.startswith(("vnni ", "rss", "load"))]
    print(f"engine rc={r.returncode} pp={pp.group(1) if pp else '?'} "
          f"dec={dec.group(1) if dec else '?'} "
          f"load={load.group(1) if load else '?'} gen_sha={sha} "
          f"n={len(ids)} {banner}", flush=True)
    if r.returncode != 0 or not pp or not dec:
        print("ENGINE STDOUT TAIL", r.stdout[-2000:])
        print("ENGINE STDERR TAIL", r.stderr[-2000:])
        raise SystemExit("engine bench run failed")
    return float(pp.group(1)), float(dec.group(1)), sha

def run_ggml():
    r = subprocess.run(
        ["taskset", "-c", "3", GGML, "-m", MODEL,
         "-p", "128", "-n", "128", "-t", "1", "-ngl", "0",
         "-r", "1", "-o", "json"],
        capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        print("GGML STDOUT TAIL", r.stdout[-2000:])
        print("GGML STDERR TAIL", r.stderr[-2000:])
        raise SystemExit("ggml bench run failed")
    rows = json.loads(r.stdout)
    pp = dec = None
    for row in rows:
        if row.get("n_prompt") == 128 and row.get("n_gen") == 0:
            pp = row["avg_ts"]
        if row.get("n_gen") == 128 and row.get("n_prompt") == 0:
            dec = row["avg_ts"]
    print(f"ggml rc=0 pp={pp:.2f} dec={dec:.2f}", flush=True)
    return pp, dec

print(f"loadavg {open('/proc/loadavg').read().strip()} "
      f"MemAvailable={mem_avail_gib():.2f}GiB", flush=True)
rows = []
for i in range(ROUNDS):
    order = ["engine", "ggml"] if i % 2 == 0 else ["ggml", "engine"]
    res = {}
    for arm in order:
        res[arm] = run_engine() if arm == "engine" else run_ggml()
    e, g = res["engine"], res["ggml"]
    rows.append((e, g))
    print(f"round {i} order={order} pp_ratio={e[0]/g[0]:.4f} "
          f"dec_ratio={e[1]/g[1]:.4f} "
          f"loadavg={open('/proc/loadavg').read().split()[0]} "
          f"MemAvailable={mem_avail_gib():.2f}GiB", flush=True)
print(f"loadavg {open('/proc/loadavg').read().strip()}")
for j, name in [(0, "pp"), (1, "dec")]:
    ratios = [e[j] / g[j] for e, g in rows]
    print(f"{name} paired median={statistics.median(ratios):.4f} "
          f"range={min(ratios):.4f}-{max(ratios):.4f} "
          f"engine_med={statistics.median([e[j] for e, g in rows]):.2f} "
          f"ggml_med={statistics.median([g[j] for e, g in rows]):.2f}")
print("gen_shas", sorted({e[2] for e, g in rows}))
