#!/usr/bin/env python3
"""s696 paired interleaved bench [VM t1]: arms from env ARMS=name:path,...
rotation order rotates each round (AB/BA generalised), pp128/gen128
--vnni auto, gen_sha asserted every run, loadavg recorded.
Paired median vs first arm is the claim under contention."""
import fcntl, hashlib, os, re, statistics, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "ids_pp128.txt")).read().split())
ARMS = [tuple(x.split(":", 1)) for x in os.environ["ARMS"].split(",")]
ROUNDS = int(os.environ.get("ROUNDS", "9"))

def run(name, path):
    r = subprocess.run(["taskset", "-c", "3", path, MODEL, "--ids", IDS,
                        "--gen", "128", "--vnni", "auto"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (name, r.returncode, r.stdout[-400:], r.stderr[-400:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert sha == "6f9867799d6f" and len(ids) == 128, (name, sha, len(ids))
    pp = float(re.search(r"prefill_tok_s=([\d.]+)", r.stdout).group(1))
    dec = float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1))
    print(f"  {name} pp={pp:.2f} dec={dec:.2f} sha={sha}", flush=True)
    return pp, dec

def main():
    lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
    print("waiting for bench lock...", flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("arms", ARMS, "loadavg before", open("/proc/loadavg").read().strip(), flush=True)
    rows = {n: [] for n, _ in ARMS}
    for i in range(ROUNDS):
        order = ARMS[i % len(ARMS):] + ARMS[:i % len(ARMS)]
        if i % 2: order = order[::-1]
        for n, p in order: rows[n].append(run(n, p))
        base = rows[ARMS[0][0]][-1]
        print(f"round {i} " + " ".join(
            f"{n}/base pp {rows[n][-1][0]/base[0]:.4f} dec {rows[n][-1][1]/base[1]:.4f}"
            for n, _ in ARMS[1:]) + f" loadavg {open('/proc/loadavg').read().split()[0]}", flush=True)
    print("loadavg after", open("/proc/loadavg").read().strip())
    base = ARMS[0][0]
    for n, _ in ARMS:
        print(f"{n} med pp {statistics.median([r[0] for r in rows[n]]):.2f} "
              f"dec {statistics.median([r[1] for r in rows[n]]):.2f}")
    for n, _ in ARMS[1:]:
        for j, lab in [(0, "pp"), (1, "dec")]:
            v = [rows[n][i][j] / rows[base][i][j] for i in range(ROUNDS)]
            print(f"{n}/{base} {lab} paired median {statistics.median(v):.4f} "
                  f"range {min(v):.4f}-{max(v):.4f} wins {sum(x>1 for x in v)}/{ROUNDS} "
                  f"ratios {[round(x,4) for x in v]}")

if __name__ == "__main__":
    sys.exit(main())
