import hashlib,json,os,re,statistics as st,subprocess,sys,time
W="/root/w";M=W+"/Qwen3-0.6B-Q4_K_M.gguf";V=W+"/engine_v17";G=W+"/llama-b13368/llama-bench"
IDS=",".join(open(W+"/llm.rattle/engine-v17/ids_pp128.txt").read().split())
R=int(os.environ.get("ROUNDS","15"));OUT=W+"/runs";os.makedirs(OUT,exist_ok=True)
EV=[V,M,"--ids",IDS,"--gen","128","--chunk","128"]
def GG(t):return [G,"-m",M,"-p","128","-n","128","-r","1","-t",str(t),"-ngl","0","-o","json"]
SEC={"t1":("39",{"A":EV,"A2":EV,"ggml":GG(1)}),
     "t2":("39,59",{"G":GG(2),"G2":GG(2)}),
     "t4":("39,59,135,155",{"G":GG(4),"G2":GG(4)})}
def stat(c):
  d={}
  for l in open("/proc/stat"):
    p=l.split()
    if p[0]=="cpu" or p[0] in ["cpu"+x for x in c]:
      v=list(map(int,p[1:]));d[p[0]]=(sum(v),v[7])
  return d
def pe(t):
  m=re.search(r"prefill_tok_s=([\d.]+) .*decode_tok_s=([\d.]+)",t)
  g=[l.split()[2] for l in t.splitlines() if l.startswith("gen ")]
  return {"pp":float(m.group(1)) if m else None,"tg":float(m.group(2)) if m else None,
          "gen_sha":hashlib.sha256(",".join(g).encode()).hexdigest()[:12]}
def pg(t):
  j=json.loads(t[t.index("["):t.rindex("]")+1])
  pp=next(x["avg_ts"] for x in j if x["n_prompt"]==128 and x["n_gen"]==0)
  tg=next(x["avg_ts"] for x in j if x["n_gen"]==128 and x["n_prompt"]==0)
  be=re.search(r"loaded CPU backend from (\S+)",t)
  return {"pp":pp,"tg":tg,"backend":os.path.basename(be.group(1)) if be else None}
def run(tag,cmd,cpus,eng):
  c=cpus.split(",");s0=stat(c);t0=time.time()
  r=subprocess.run(["taskset","-c",cpus]+cmd,capture_output=True,text=True)
  s1=stat(c);txt=r.stdout+"\n"+r.stderr
  open(f"{OUT}/{tag}.txt","w").write(txt)
  res=pe(txt) if eng else pg(r.stdout+r.stderr)
  dt=sum(s1[k][0]-s0[k][0] for k in s0 if k!="cpu");ds=sum(s1[k][1]-s0[k][1] for k in s0 if k!="cpu")
  res.update(tag=tag,rc=r.returncode,wall=round(time.time()-t0,2),steal_pct=round(100*ds/dt,3) if dt else None,
             load=open("/proc/loadavg").read().split()[0])
  print(json.dumps(res),flush=True);return res
def iqr(v):
  q=st.quantiles(v,n=4,method="inclusive");return q[2]-q[0]
allres={}
for sec in sys.argv[1:] or SEC:
  cpus,cs=SEC[sec];names=list(cs)
  for n in names: run(f"{sec}_warm_{n}",cs[n],cpus,n.startswith("A"))
  rows=[]
  for i in range(R):
    k=i%len(names);order=names[k:]+names[:k]
    for n in order:
      x=run(f"{sec}_r{i+1}_{n}",cs[n],cpus,n.startswith("A"));x.update(name=n,round=i+1);rows.append(x)
  allres[sec]=rows
  json.dump(allres,open(W+"/results.json","w"),indent=1)
  a,b=names[0],names[1]
  for met in ("pp","tg"):
    pr=[next(r[met] for r in rows if r["name"]==b and r["round"]==j)/next(r[met] for r in rows if r["name"]==a and r["round"]==j) for j in range(1,R+1)]
    md=st.median(pr)
    print(f"SUM {sec} {b}/{a} {met}: median={md:.4f} IQR%={100*iqr(pr)/md:.2f} min={min(pr):.4f} max={max(pr):.4f}",flush=True)
    for n in names:
      v=[r[met] for r in rows if r["name"]==n];print(f"SUM {sec} {n} {met}: median={st.median(v):.2f} min={min(v):.2f} max={max(v):.2f}",flush=True)
    if "ggml" in names:
      pr=[next(r[met] for r in rows if r["name"]=="A" and r["round"]==j)/next(r[met] for r in rows if r["name"]=="ggml" and r["round"]==j) for j in range(1,R+1)]
      print(f"SUM {sec} A/ggml {met}: paired_median={st.median(pr):.4f} IQR%={100*iqr(pr)/st.median(pr):.2f}",flush=True)
  sh=sorted({r.get("gen_sha") for r in rows if r["name"].startswith("A")})
  print(f"SUM {sec} gen_sha_set={sh} steal_max={max(r['steal_pct'] or 0 for r in rows)} steal_median={st.median([r['steal_pct'] or 0 for r in rows])}",flush=True)
print("BENCH_DONE",flush=True)
