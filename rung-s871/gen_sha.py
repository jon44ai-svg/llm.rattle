#!/usr/bin/env python3
"""s871 H5: default arm == pad == exact gen_sha pp128/gen128."""
import fcntl, hashlib, os, subprocess, sys
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN=os.environ.get("ENGINE_BIN","/tmp/s871/engine_residue/engine_residue")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=",".join(open(os.path.join(ROOT,"engine-v20-residue/ids_pp128.txt")).read().split())
lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); fcntl.flock(lock,fcntl.LOCK_EX)
ok=True
for arm in ("default","pad","exact"):
    a=[] if arm=="default" else ["--smallt",arm]
    r=subprocess.run(["taskset","-c","3",BIN,MODEL,"--ids",IDS,"--gen","128",
      "--vnni","auto"]+a,capture_output=True,text=True,timeout=900)
    ids=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha=hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]
    print(arm,"rc",r.returncode,"gen_sha",sha,"n",len(ids),flush=True)
    ok &= r.returncode==0 and sha=="6f9867799d6f" and len(ids)==128
print("ALL PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
