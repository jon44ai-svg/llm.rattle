#!/usr/bin/env python3
"""Serial quiet benches s562/s561/s581/s583 [VM t1]. See README hypotheses."""
import json, os, re, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
M4 = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
M8 = os.path.expanduser("~/workspace/llm-test-vm/models/Qwen3-0.6B-Q8_0.gguf")
BIN = "/tmp/micros-v20/engine_v20vnni"
IDS128 = ",".join(open(f"{ROOT}/engine-v20-vnni/ids_pp128.txt").read().split())
IDS512 = ",".join([IDS128]*4)
def load1(): return float(open("/proc/loadavg").read().split()[0])
def wait_quiet(tag, cap=600):
    t0=time.time()
    while load1() >= 2.0 and time.time()-t0 < cap: time.sleep(20)
    print(f"[{tag}] load1={load1():.2f} waited={time.time()-t0:.0f}s quiet={load1()<2.0}", flush=True)
    return load1()
def run(bin_, args, tag):
    r = subprocess.run(["taskset","-c","3",bin_,*args], capture_output=True, text=True, timeout=1800)
    open(f"{HERE}/{tag}.txt","w").write(r.stdout + "\nSTDERR\n" + r.stderr + f"\nrc={r.returncode}\n")
    g = lambda p: (re.search(p, r.stdout).group(1) if re.search(p, r.stdout) else None)
    d = {"rc":r.returncode,"pp":g(r"prefill_tok_s=([\d.]+)"),"dec":g(r"decode_tok_s=([\d.]+)"),
         "gen_sha":g(r"gen_sha=([0-9a-f]+)"),"load1":round(load1(),2)}
    print(tag, d, flush=True); return d
def paired(rows, a, b, key):
    v=[float(r[a][key])/float(r[b][key]) for r in rows if r[a][key] and r[b][key]]
    return {"n":len(v),"median":round(statistics.median(v),4),"range":[round(min(v),4),round(max(v),4)],"vals":[round(x,4) for x in v]}
res = {}
# Phase A s562
wait_quiet("s562")
rows=[]
for i in range(7):
    order = ["64","128"] if i%2==0 else ["128","64"]; r={}
    for c in order: r[c]=run(BIN,[M4,"--ids",IDS512,"--gen","8","--chunk",c,"--vnni","auto"],f"s562_r{i}_chunk{c}")
    rows.append(r)
res["s562"]={"rows":rows,"pp128_over_64":paired(rows,"128","64","pp"),"dec128_over_64":paired(rows,"128","64","dec"),
             "gen_shas":sorted({r[c]["gen_sha"] for r in rows for c in r})}
# Phase B s561/s581 engine
wait_quiet("s561s581")
rows=[]
for i in range(5):
    order=["off","auto"] if i%2==0 else ["auto","off"]; r={}
    for m in order: r[m]=run(BIN,[M4,"--ids",IDS128,"--gen","128","--chunk","128","--vnni",m],f"s561_r{i}_{m}")
    rows.append(r)
res["s561_s581_engine"]={"rows":rows,"pp_auto_over_off":paired(rows,"auto","off","pp"),
    "dec_auto_over_off":paired(rows,"auto","off","dec"),"gen_shas":sorted({r[m]["gen_sha"] for r in rows for m in r})}
# Phase C s581 micro
wait_quiet("s581micro")
subprocess.run(["bash","-c",f"cd {ROOT}/perf-vnni-decode && bash build.sh"],check=True,capture_output=True,text=True)
r=subprocess.run(["taskset","-c","3",f"{ROOT}/perf-vnni-decode/bench"],capture_output=True,text=True,timeout=900)
open(f"{HERE}/s581_micro.txt","w").write(r.stdout+r.stderr+f"\nrc={r.returncode} load1={load1():.2f}\n")
print(r.stdout[-600:],flush=True); res["s581_micro"]={"rc":r.returncode,"tail":r.stdout.strip().splitlines()[-3:]}
os.unlink(f"{ROOT}/perf-vnni-decode/bench")
# Phase D s583
wait_quiet("s583")
res["s583_v20_reject"]=run(BIN,[M8,"--gen","4"], "s583_v20_q8reject")
subprocess.run(["bash","-c","rm -rf /tmp/q8int && mkdir -p /tmp/q8int && cd ~/workspace/llm.rattle && git archive quill/s583 engine-v19-kvauto-q8int | tar -x -C /tmp/q8int"],check=True)
b=subprocess.run(["bash","-c","cd /tmp/q8int/engine-v19-kvauto-q8int && OUT=/tmp/q8int/out bash build.sh"],capture_output=True,text=True,timeout=1800)
open(f"{HERE}/s583_build.txt","w").write(b.stdout+b.stderr+f"\nrc={b.returncode}\n"); print("q8 build rc",b.returncode,flush=True)
qb="/tmp/q8int/out/engine_v19kvauto_q8int"
import glob; print("q8 bins",glob.glob("/tmp/q8int/out/*"),flush=True)
if not os.path.exists(qb):
    cand=[p for p in glob.glob("/tmp/q8int/out/*") if os.access(p,os.X_OK) and os.path.isfile(p)]
    qb=cand[0] if cand else qb
res["s583_paris"]=run(qb,[M8,"--gen","20","--chunk","128"],"s583_realq8_paris")
txt=open(f"{HERE}/s583_realq8_paris.txt").read(); res["s583_paris"]["paris"]="Paris" in txt
res["s583_paris"]["fallback197"]="fallback=197" in txt
a=run(qb,[M8,"--ids",IDS128,"--gen","32","--chunk","32"],"s583_realq8_chunk32")
c=run(qb,[M8,"--ids",IDS128,"--gen","32","--chunk","128"],"s583_realq8_chunk128")
res["s583_chunk"]={"32":a,"128":c,"equal":a["gen_sha"]==c["gen_sha"] and a["gen_sha"] is not None}
json.dump(res,open(f"{HERE}/results.json","w"),indent=1)
print(json.dumps({k:v for k,v in res.items() if k not in ("s562","s561_s581_engine")},indent=1))
print("s562",res["s562"]["pp128_over_64"],res["s562"]["dec128_over_64"],res["s562"]["gen_shas"])
print("s561",res["s561_s581_engine"]["pp_auto_over_off"],res["s561_s581_engine"]["dec_auto_over_off"],res["s561_s581_engine"]["gen_shas"])
