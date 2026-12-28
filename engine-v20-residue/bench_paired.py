#!/usr/bin/env python3
"""s678 paired interleaved bench [VM t1]: candidate (s675+s674) auto vs
shipped-v20-auto, pp128/gen128, AB/BA rounds, gen_sha asserted
every run. Serialized via flock; loadavg recorded (paired
median is the claim under contention, absolutes unquotable).
Env: SHIPPED_BIN, CAND_BIN, ROUNDS (default 9)."""
import fcntl
import hashlib
import os
import re
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
ARMS = {
    "shipped": os.environ.get("SHIPPED_BIN", "/tmp/engine_v20_shipped"),
    "cand": os.environ.get("CAND_BIN", "/tmp/residue-combined/engine_residue"),
}
ROUNDS = int(os.environ.get("ROUNDS", "9"))


def loadavg():
    return open("/proc/loadavg").read().strip()


def run(arm):
    r = subprocess.run(
        ["taskset", "-c", "3", ARMS[arm], MODEL,
         "--ids", IDS, "--gen", "128", "--vnni", "auto"],
        capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (arm, r.returncode, r.stdout[-500:], r.stderr[-500:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines()
           if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert sha == "6f9867799d6f" and len(ids) == 128, (arm, sha, len(ids))
    pp = float(re.search(r"prefill_tok_s=([\d.]+)", r.stdout).group(1))
    dec = float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1))
    load = float(re.search(r"load_s=([\d.]+)", r.stdout).group(1))
    print(f"  {arm} pp={pp:.2f} dec={dec:.2f} load_s={load:.2f} sha={sha}",
          flush=True)
    return pp, dec, load


def main():
    lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
    print("waiting for bench lock...", flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("loadavg before", loadavg(), flush=True)
    rows = []
    for i in range(ROUNDS):
        order = ["shipped", "cand"] if i % 2 == 0 else ["cand", "shipped"]
        res = {a: run(a) for a in order}
        pp_r = res["cand"][0] / res["shipped"][0]
        dec_r = res["cand"][1] / res["shipped"][1]
        rows.append((pp_r, dec_r, res["shipped"], res["cand"]))
        print(f"round {i} pp_ratio {pp_r:.4f} dec_ratio {dec_r:.4f} "
              f"loadavg {loadavg()}", flush=True)
    print("loadavg after", loadavg())
    for j, name in [(0, "pp"), (1, "dec")]:
        v = [r[j] for r in rows]
        print(f"{name} paired median {statistics.median(v):.4f} "
              f"range {min(v):.4f}-{max(v):.4f} "
              f"ratios {[round(x, 4) for x in v]}")
    for arm, idx in [("shipped", 2), ("cand", 3)]:
        print(arm, "med pp %.2f dec %.2f load_s %.2f" % (
            statistics.median([r[idx][0] for r in rows]),
            statistics.median([r[idx][1] for r in rows]),
            statistics.median([r[idx][2] for r in rows])))


if __name__ == "__main__":
    sys.exit(main())
