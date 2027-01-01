#!/usr/bin/env python3
"""s864 paired e2e [VM t1]: same binary --vnni auto vs +--tiled,
pp128/gen128 ABBA, gen_sha asserted, HWM per arm; Paris both."""
import fcntl, hashlib, os, re, statistics, subprocess, sys
BIN=os.environ.get("BIN","/tmp/s864-eng/engine_residue")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=",".join(open("engine-v20-residue/ids_pp128.txt").read().split())
ROUNDS=int(os.environ.get("ROUNDS","9"))
def run(tiled,paris=False):
 a=["taskset","-c","3",BIN,MODEL,"--vnni","auto"]+(["--tiled"] if tiled else [])
 if not paris: a+=["--ids",IDS,"--gen","128"]
 r=subprocess.run(a,capture_output=True,text=True,timeout=900)
 assert r.returncode==0,(tiled,r.stdout[-800:],r.stderr[-800:])
 if paris:
  assert "Paris" in r.stdout, r.stdout[-500:]
  if tiled: assert "tiled requested=1 active=1" in r.stdout
  print(f"paris tiled={tiled} PASS"); return None
 ids=[l.split()[2] for l in r.stdout.splitlines() if l.startswith("gen ")]
 sha=hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
 assert sha=="6f9867799d6f" and len(ids)==128,(tiled,sha,len(ids))
 if tiled: assert "tiled requested=1 active=1" in r.stdout, r.stdout[:2000]
 pp=float(re.search(r"prefill_tok_s=([\d.]+)",r.stdout).group(1))
 dec=float(re.search(r"decode_tok_s=([\d.]+)",r.stdout).group(1))
 hwm=max(int(x) for x in re.findall(r"hwm_kb=(\d+)",r.stdout))
 load=float(re.search(r"load_s=([\d.]+)",r.stdout).group(1))
 print(f"  tiled={tiled} pp={pp:.2f} dec={dec:.2f} hwm_kb={hwm} load_s={load:.2f} sha={sha}",flush=True)
 return pp,dec,hwm,load
lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); fcntl.flock(lock,fcntl.LOCK_EX)
print("loadavg",open("/proc/loadavg").read().strip(),flush=True)
run(False,True); run(True,True)
rows=[]
for i in range(ROUNDS):
 order=[False,True] if i%2==0 else [True,False]
 res={a:run(a) for a in order}
 rows.append((res[True][0]/res[False][0],res[False],res[True]))
 print(f"round {i} pp_ratio {rows[-1][0]:.4f} loadavg {open('/proc/loadavg').read().strip()}",flush=True)
v=[r[0] for r in rows]
print(f"pp paired median {statistics.median(v):.4f} range {min(v):.4f}-{max(v):.4f} ratios {[round(x,4) for x in v]}")
for name,idx in [("repack",1),("tiled",2)]:
 print(name,"med pp %.2f dec %.2f hwm_kb %d load_s %.2f"%(statistics.median([r[idx][0] for r in rows]),
  statistics.median([r[idx][1] for r in rows]),statistics.median([r[idx][2] for r in rows]),
  statistics.median([r[idx][3] for r in rows])))
