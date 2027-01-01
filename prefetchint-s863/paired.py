#!/usr/bin/env python3
"""s863 paired decode [VM t1]: same binary RATTLE_PREFETCH off vs 1,
AB/BA interleaved pp128/gen128, gen_sha asserted every run."""
import fcntl, hashlib, os, re, statistics, subprocess
BIN = os.environ.get("BIN", "/tmp/s863-out/engine_residue")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open("engine-v20-residue/ids_pp128.txt").read().split())
def run(on):
    env = dict(os.environ, RATTLE_PREFETCH="1" if on else "0")
    r = subprocess.run(["taskset","-c","3",BIN,MODEL,"--ids",IDS,
                        "--gen","128","--vnni","auto"],
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-400:]
    ids = [l.split()[2] for l in r.stdout.splitlines() if l.startswith("gen ")]
    sha = hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert sha == "6f9867799d6f" and len(ids) == 128, sha
    pp = float(re.search(r"prefill_tok_s=([\d.]+)", r.stdout).group(1))
    dec = float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1))
    print(f"  {'on ' if on else 'off'} pp={pp:.2f} dec={dec:.2f} sha={sha}", flush=True)
    return pp, dec
lock = open("/tmp/llm-rattle-quiet-bench.lock","w"); fcntl.flock(lock, fcntl.LOCK_EX)
print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
for on in (False, True):  # Paris both arms
    env = dict(os.environ, RATTLE_PREFETCH="1" if on else "0")
    r = subprocess.run(["taskset","-c","3",BIN,MODEL,"--vnni","auto"],
                       capture_output=True, text=True, timeout=900, env=env)
    assert "Paris" in r.stdout, r.stdout[-300:]
    print("Paris", "on" if on else "off", "PASS", flush=True)
rows = []
for i in range(9):
    order = [False, True] if i % 2 == 0 else [True, False]
    res = {a: run(a) for a in order}
    rows.append((res[True][0]/res[False][0], res[True][1]/res[False][1]))
    print(f"round {i} pp {rows[-1][0]:.4f} dec {rows[-1][1]:.4f} "
          f"loadavg {open('/proc/loadavg').read().split()[0]}", flush=True)
for j, n in [(0,"pp"),(1,"dec")]:
    v = [r[j] for r in rows]
    print(f"{n} paired median {statistics.median(v):.4f} range "
          f"{min(v):.4f}-{max(v):.4f} ratios {[round(x,4) for x in v]}")
