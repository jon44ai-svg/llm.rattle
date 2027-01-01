#!/usr/bin/env python3
"""s868 paired ABBA e2e [VM t1]: --smallt pad vs exact,
n=33/48/65/100, gen8, ids identical asserted every pair.
Env: BIN, ROUNDS (default 7)."""
import fcntl, hashlib, os, re, statistics, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get("BIN", "/tmp/exactall-s868/engine_residue")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = open(os.path.join(ROOT, "engine-v20-residue/ids_pp128.txt")).read().split()
ROUNDS = int(os.environ.get("ROUNDS", "7"))

def run(n, arm):
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--ids",
        ",".join(IDS[:n]), "--gen", "8", "--smallt", arm],
        capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (n, arm, r.stdout[-400:], r.stderr[-400:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    pp = float(re.search(r"prefill_tok_s=([\d.]+)", r.stdout).group(1))
    chunk = [ln for ln in r.stdout.splitlines() if ln.startswith("chunk ")]
    return pp, ids, chunk

lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
print("waiting for bench lock...", flush=True)
fcntl.flock(lock, fcntl.LOCK_EX)
print("loadavg before", open("/proc/loadavg").read().strip(), flush=True)
for n in [int(x) for x in os.environ.get("NS","33,48,65,100").split(",")]:
    ratios = []
    for i in range(ROUNDS):
        order = ["pad", "exact"] if i % 2 == 0 else ["exact", "pad"]
        res = {a: run(n, a) for a in order}
        assert res["pad"][1] == res["exact"][1] and len(res["pad"][1]) >= 1, (n, i, res["pad"][1], res["exact"][1])  # EOS may stop <8
        ratio = res["exact"][0] / res["pad"][0]
        ratios.append(ratio)
        print(f"n={n} round {i} pad_pp={res['pad'][0]:.2f} exact_pp={res['exact'][0]:.2f} "
              f"ratio={ratio:.4f} ids_equal=1 loadavg={open('/proc/loadavg').read().split()[0]}", flush=True)
        if i == 0:
            print(" pad chunk:", res["pad"][2]); print(" exact chunk:", res["exact"][2])
    print(f"n={n} median ratio {statistics.median(ratios):.4f} "
          f"range {min(ratios):.4f}-{max(ratios):.4f} ratios {[round(x,4) for x in ratios]}", flush=True)
print("loadavg after", open("/proc/loadavg").read().strip())
