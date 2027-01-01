#!/usr/bin/env python3
"""s867 paired ABBA smallt exact vs pad e2e pp n=1..128 [VM t1].
Env: ENGINE_BIN, PAIRS (default 2), NS (csv subset for smoke)."""
import fcntl, json, os, re, statistics, subprocess, sys, time
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
BIN=os.environ.get("ENGINE_BIN","/tmp/s867/engine_residue")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=open(os.path.join(ROOT,"engine-v20-residue/ids_pp128.txt")).read().split()
assert len(IDS)==128
PAIRS=int(os.environ.get("PAIRS","2"))
NS=[int(x) for x in os.environ.get("NS","1,2,3,4,8,16,24,29,30,31,32,33,48,63,64,65,96,100,127,128").split(",")]
OUT=os.environ.get("OUT",os.path.join(HERE,"results.jsonl"))
def run(n,arm):
    ids=",".join(IDS[:n])
    r=subprocess.run(["taskset","-c","3",BIN,MODEL,"--ids",ids,"--gen","4",
                      "--vnni","auto","--smallt",arm],
                     capture_output=True,text=True,timeout=300)
    assert r.returncode==0,(n,arm,r.stdout[-400:],r.stderr[-400:])
    pp=float(re.search(r"prefill_tok_s=([\d.]+)",r.stdout).group(1))
    gen=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    cks=re.search(r"checksum ([-\d.]+)",r.stdout).group(1)
    return {"n":n,"arm":arm,"ms":n/pp*1000,"pp_tok_s":pp,"gen":gen,"checksum":cks,
            "loadavg":open("/proc/loadavg").read().split()[:3]}
def main():
    lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); print("waiting lock",flush=True)
    fcntl.flock(lock,fcntl.LOCK_EX)
    print("host",open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0],
          "loadavg",open("/proc/loadavg").read().strip(),"pairs",PAIRS,flush=True)
    done=set()
    if os.path.exists(OUT):
        for ln in open(OUT):
            d=json.loads(ln); done.add(d["n"])
    fh=open(OUT,"a")
    for n in NS:
        if n in done: continue
        arms=["pad","exact"] if n%2 else ["exact","pad"]
        seq=arms+arms[::-1]  # ABBA, PAIRS=2
        if PAIRS!=2: seq=(arms*PAIRS)
        runs=[run(n,a) for a in seq]
        assert len({tuple(r["gen"]) for r in runs})==1,(n,runs)
        assert len({r["checksum"] for r in runs})==1,(n,runs)
        pad=[r["ms"] for r in runs if r["arm"]=="pad"]
        ex=[r["ms"] for r in runs if r["arm"]=="exact"]
        ratios=[p/e for p,e in zip(pad,ex)]
        rec={"n":n,"pad_ms":pad,"exact_ms":ex,"ratios":ratios,
             "median_ratio":statistics.median(ratios),
             "gen":runs[0]["gen"],"checksum":runs[0]["checksum"],
             "loadavg":runs[-1]["loadavg"],"ts":time.time()}
        fh.write(json.dumps(rec)+"\n"); fh.flush()
        print(f"n={n} pad={statistics.median(pad):.1f}ms exact={statistics.median(ex):.1f}ms "
              f"ratio={rec['median_ratio']:.3f} ratios={[round(x,3) for x in ratios]} "
              f"load={rec['loadavg']}",flush=True)
    print("loadavg end",open("/proc/loadavg").read().strip())
if __name__=="__main__": main()
