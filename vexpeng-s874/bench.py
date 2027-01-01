#!/usr/bin/env python3
"""s874 paired decode ctx512/2048 [VM t1]: same binary --vexp off/on,
AB/BA, flock-serialized, gen32. Prompt = ids_pp128 repeated."""
import fcntl,hashlib,os,re,statistics,subprocess,sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN=os.environ.get("BIN","/tmp/vexpeng-s874/engine_residue")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BASE=open(os.path.join(ROOT,"engine-v20-residue/ids_pp128.txt")).read().split()
def run(ctx,vexp):
    ids=",".join((BASE*((ctx//len(BASE))+1))[:ctx])
    args=["taskset","-c","3",BIN,MODEL,"--ids",ids,"--gen","32","--vnni","auto"]+(["--vexp"] if vexp else [])
    r=subprocess.run(args,capture_output=True,text=True,timeout=1800)
    assert r.returncode==0,(r.returncode,r.stdout[-400:],r.stderr[-400:])
    g=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    pp=float(re.search(r"prefill_tok_s=([\d.]+)",r.stdout).group(1))
    dec=float(re.search(r"decode_tok_s=([\d.]+)",r.stdout).group(1))
    sha=hashlib.sha256(",".join(g).encode()).hexdigest()[:12]
    print(f"  ctx{ctx} vexp={int(vexp)} pp={pp:.2f} dec={dec:.2f} sha={sha} n={len(g)}",flush=True)
    return pp,dec,sha
lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); print("waiting flock",flush=True); fcntl.flock(lock,fcntl.LOCK_EX)
print("loadavg",open("/proc/loadavg").read().strip(),flush=True)
for ctx,rounds in [(512,7),(2048,5)]:
    rows=[]
    for i in range(rounds):
        order=[False,True] if i%2==0 else [True,False]
        res={v:run(ctx,v) for v in order}
        rows.append((res[True][0]/res[False][0],res[True][1]/res[False][1]))
        print(f"ctx{ctx} round{i} pp_ratio {rows[-1][0]:.4f} dec_ratio {rows[-1][1]:.4f} loadavg {open('/proc/loadavg').read().strip()}",flush=True)
    for j,name in [(0,"pp"),(1,"dec")]:
        v=[r[j] for r in rows]
        print(f"ctx{ctx} {name} paired median {statistics.median(v):.4f} range {min(v):.4f}-{max(v):.4f} ratios {[round(x,4) for x in v]}")
print("loadavg after",open("/proc/loadavg").read().strip())
