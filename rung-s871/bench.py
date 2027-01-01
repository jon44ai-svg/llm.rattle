#!/usr/bin/env python3
"""s871 paired pad/exact/rung e2e pp near block tops [VM t1]."""
import fcntl, json, os, re, statistics, subprocess, time
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
BIN=os.environ.get("ENGINE_BIN","/tmp/s871/engine_residue/engine_residue")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(ROOT,"engine-v20-residue/ids_pp128.txt")).read().split()
NS=[int(x) for x in os.environ.get("NS","29,30,31,32,33,48,61,62,63,64,65,93,94,95,96,100,125,126,127,128").split(",")]
PAIRS=int(os.environ.get("PAIRS","2")); OUT=os.environ.get("OUT",os.path.join(HERE,"results.jsonl"))
def run(n,arm):
    a=[] if arm=="default" else ["--smallt",arm]
    r=subprocess.run(["taskset","-c","3",BIN,MODEL,"--ids",",".join(IDS[:n]),
      "--gen","4","--vnni","auto"]+a,capture_output=True,text=True,timeout=600)
    assert r.returncode==0,(n,arm,r.stdout[-300:],r.stderr[-300:])
    pp=float(re.search(r"prefill_tok_s=([\d.]+)",r.stdout).group(1))
    t=int(re.search(r"chunk pos=0 n=\d+ t=(\d+)",r.stdout).group(1))
    gen=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    return {"n":n,"arm":arm,"t":t,"ms":n/pp*1000,"gen":gen,
            "checksum":re.search(r"checksum ([-\d.]+)",r.stdout).group(1),
            "loadavg":open("/proc/loadavg").read().split()[:3]}
def main():
    lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); print("waiting lock",flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    print("loadavg",open("/proc/loadavg").read().strip(),"pairs",PAIRS,flush=True)
    done=set()
    if os.path.exists(OUT):
        for ln in open(OUT): done.add(json.loads(ln)["n"])
    fh=open(OUT,"a")
    for n in NS:
        if n in done: continue
        arms=["pad","exact","rung"]; runs=[]
        for p in range(PAIRS):
            order=arms[p%3:]+arms[:p%3]
            if p%2: order=order[::-1]
            runs+=[run(n,a) for a in order]
        assert len({tuple(r["gen"]) for r in runs})==1,(n,runs)
        assert len({r["checksum"] for r in runs})==1,(n,runs)
        rec={"n":n,"runs":runs,"gen":runs[0]["gen"],"ts":time.time()}
        for arm in arms:
            ms=[r["ms"] for r in runs if r["arm"]==arm]
            rec[arm+"_ms"]=ms; rec[arm+"_t"]=[r["t"] for r in runs if r["arm"]==arm][0]
        pad=rec["pad_ms"]
        for arm in ("exact","rung"):
            rec[arm+"_ratios"]=[p/e for p,e in zip(pad,rec[arm+"_ms"])]
            rec[arm+"_median"]=statistics.median(rec[arm+"_ratios"])
        fh.write(json.dumps(rec)+"\n"); fh.flush()
        print(f"n={n} t pad/exact/rung={rec['pad_t']}/{rec['exact_t']}/{rec['rung_t']} "
              f"pad={statistics.median(pad):.0f}ms exact_ratio={rec['exact_median']:.3f} "
              f"{[round(x,3) for x in rec['exact_ratios']]} rung_ratio={rec['rung_median']:.3f} "
              f"load={runs[-1]['loadavg']}",flush=True)
    print("loadavg end",open("/proc/loadavg").read().strip())
if __name__=="__main__": main()
