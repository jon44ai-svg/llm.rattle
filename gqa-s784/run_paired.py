#!/usr/bin/env python3
"""s784 paired [VM t1]: --attn gqa vs simd, pp128/gen128, AB/BA,
gen_sha asserted exact every run. Same binary, flag only."""
import fcntl, hashlib, os, re, statistics, subprocess
BIN="/tmp/gqa-s784/engine_residue"
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=",".join(open(os.path.join(os.path.dirname(__file__),"..","engine-v20-residue","ids_pp128.txt")).read().split())
def run(mode):
    r=subprocess.run(["taskset","-c","3",BIN,MODEL,"--ids",IDS,"--gen","128",
                      "--vnni","auto","--attn",mode],capture_output=True,text=True,timeout=900)
    assert r.returncode==0,(mode,r.stdout[-400:],r.stderr[-400:])
    ids=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha=hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    assert sha=="6f9867799d6f" and len(ids)==128,(mode,sha,len(ids))
    pp=float(re.search(r"prefill_tok_s=([\d.]+)",r.stdout).group(1))
    dec=float(re.search(r"decode_tok_s=([\d.]+)",r.stdout).group(1))
    print(f"  {mode} pp={pp:.2f} dec={dec:.2f} sha={sha}",flush=True)
    return pp,dec
lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); fcntl.flock(lock,fcntl.LOCK_EX)
print("loadavg",open("/proc/loadavg").read().strip(),flush=True)
rows=[]
for i in range(5):
    order=["simd","gqa"] if i%2==0 else ["gqa","simd"]
    res={m:run(m) for m in order}
    rows.append((res["gqa"][0]/res["simd"][0],res["gqa"][1]/res["simd"][1]))
    print(f"round {i} pp_ratio {rows[-1][0]:.4f} dec_ratio {rows[-1][1]:.4f}",flush=True)
print(f"RESULT paired pp_median={statistics.median(r[0] for r in rows):.4f} "
      f"dec_median={statistics.median(r[1] for r in rows):.4f} loadavg={open('/proc/loadavg').read().strip()}")
