#!/usr/bin/env python3
"""bench-fair6 s455: A kvauto f32 orig / B v19 orig / C ggml b13368, pp128 gen128 t1 taskset3, 5r Latin. Hypotheses in README pre-registered."""
import hashlib,json,os,re,statistics,subprocess,time
HERE=os.path.dirname(os.path.abspath(__file__)); WS=os.path.expanduser("~/workspace")
MODEL=os.path.join(WS,"models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(WS,"llm.rattle/engine-v19-kvauto/ids_pp128.txt")).read().split(); assert len(IDS)==128
CSV=",".join(IDS)
A="/tmp/bench6/engine_v19kvauto"; B="/tmp/bench6b/engine_v19"
BENCH=os.path.join(WS,"llm-test-vm/llama-b13368/llama-b13368/llama-bench")
CMDS={"A_kvauto":[A,MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"],
"B_v19":[B,MODEL,"--ids",CSV,"--gen","128","--prefill","orig-drop","--chunk","64"],
"C_ggml":[BENCH,"-m",MODEL,"-p","128","-n","128","-r","1","-t","1","-ngl","0"]}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for blk in iter(lambda:f.read(1<<20),b''): h.update(blk)
 return h.hexdigest()
def parse_e(t):
 m=re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) decode_tok_s=([\d.]+)",t)
 gen=[l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
 rss=re.findall(r"hwm_kb=(\d+)",t)
 return {"pp":float(m.group(3)) if m else None,"tg":float(m.group(6)) if m else None,
 "gen_sha":hashlib.sha256(",".join(gen).encode()).hexdigest()[:12],"gen_n":len(gen),
 "peak_hwm_kb":max(map(int,rss)) if rss else None,"paris":"Paris" in t}
def parse_g(t):
 pp=re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±",t); tg=re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±",t)
 be=re.search(r"loaded CPU backend from (\S+)",t); bd=re.search(r"build: (\S+ \(\d+\))",t)
 return {"pp":float(pp.group(1)) if pp else None,"tg":float(tg.group(1)) if tg else None,
 "backend":os.path.basename(be.group(1)) if be else None,"build":bd.group(1) if bd else None}
def run(tag,cmd,parse):
 out=os.path.join(HERE,f"run_{tag}.txt"); l0=open("/proc/loadavg").read().split()[:3]; t0=time.time()
 with open(out,"w") as f:
  f.write("$ taskset -c 3 "+" ".join("<ids>" if c==CSV else c for c in cmd)+"\n"); f.flush()
  rc=subprocess.run(["taskset","-c","3"]+cmd,stdout=f,stderr=subprocess.STDOUT).returncode
 r=parse(open(out).read()); r.update(tag=tag,rc=rc,wall_s=round(time.time()-t0,2),load_before=l0,
  load_after=open("/proc/loadavg").read().split()[:3],
  start_ist=time.strftime("%Y-%m-%dT%H:%M:%S+02:00",time.gmtime(t0+7200)))
 print(json.dumps(r),flush=True); return r
meta={"start_ist":time.strftime("%Y-%m-%dT%H:%M:%S+02:00",time.gmtime(time.time()+7200)),
 "main":"7882706","model_sha256":sha(MODEL),"A_sha256":sha(A),"B_sha256":sha(B),
 "loadavg_start":open("/proc/loadavg").read().split()[:3]}
print(json.dumps(meta),flush=True)
verify=[]
for name,exe in [("A_kvauto",A),("B_v19",B)]:
 r=run(f"verify_{name}_paris",[exe,MODEL,"--prompt","What is the capital of France?","--gen","32","--prefill","orig-drop"],parse_e)
 r["name"]=name; verify.append(r)
names=list(CMDS); orders=[names,names[1:]+names[:1],names[2:]+names[:2]]
results=[]
for i in range(5):
 for pos,name in enumerate(orders[i%3],1):
  r=run(f"t1_r{i+1}p{pos}_{name}",CMDS[name],parse_g if name=="C_ggml" else parse_e)
  r.update(name=name,round=i+1,pos=pos); results.append(r)
lines=[]; summ={"medians":{},"ratios":{}}
med={}
for name in names:
 rs=[r for r in results if r["name"]==name]; med[name]={}
 for metric in ("pp","tg"):
  vals=[r[metric] for r in rs]; med[name][metric]=statistics.median(vals)
  summ["medians"][f"{name}_{metric}"]={"vals":vals,"median":med[name][metric]}
  lines.append(f"[VM t1] {name} {metric}: vals={vals} median={med[name][metric]:.2f}")
for name in names[:2]:
 for metric in ("pp","tg"):
  paired=[round(next(r[metric] for r in results if r["name"]==name and r["round"]==i)/
   next(r[metric] for r in results if r["name"]=="C_ggml" and r["round"]==i),4) for i in range(1,6)]
  e={"median_ratio":round(med[name][metric]/med["C_ggml"][metric],4),"paired":paired,
     "paired_median":round(statistics.median(paired),4)}
  summ["ratios"][f"{name}/C_ggml_{metric}"]=e
  lines.append(f"[VM t1] ratio {name}/C_ggml {metric}: median={e['median_ratio']:.4f} paired={paired} paired_median={e['paired_median']:.4f}")
for metric in ("pp","tg"):
 paired=[round(next(r[metric] for r in results if r["name"]=="A_kvauto" and r["round"]==i)/
  next(r[metric] for r in results if r["name"]=="B_v19" and r["round"]==i),4) for i in range(1,6)]
 e={"median_ratio":round(med["A_kvauto"][metric]/med["B_v19"][metric],4),"paired":paired,
    "paired_median":round(statistics.median(paired),4)}
 summ["ratios"][f"A_kvauto/B_v19_{metric}"]=e
 lines.append(f"[VM t1] ratio A_kvauto/B_v19 {metric}: median={e['median_ratio']:.4f} paired={paired} paired_median={e['paired_median']:.4f}")
lines.append(f"gen_sha A/B: {sorted({r['gen_sha'] for r in results if 'gen_sha' in r})} paris_verify={[v['paris'] for v in verify]}")
lines.append(f"load_before_1m: {[r['load_before'][0] for r in results]}")
meta["end_ist"]=time.strftime("%Y-%m-%dT%H:%M:%S+02:00",time.gmtime(time.time()+7200))
meta["loadavg_end"]=open("/proc/loadavg").read().split()[:3]
summary="\n".join(lines); print(summary)
json.dump({"meta":meta,"verify":verify,"runs":results,"summary":summ},open(os.path.join(HERE,"results.json"),"w"),indent=1)
open(os.path.join(HERE,"summary.txt"),"w").write(summary+"\n")
