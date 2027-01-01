#!/usr/bin/env python3
"""s781 paired bench: same binary --attn simd vs online, ctx512/2048.
Also f32 exactness model (shipped 3-pass vs online order)."""
import fcntl, hashlib, os, random, re, statistics, struct, subprocess, sys
BIN=os.environ.get("BIN","/tmp/s781/engine_residue")
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS128=open(os.path.join(os.path.dirname(__file__),"..","engine-v20-residue","ids_pp128.txt")).read().split()
f32=lambda x: struct.unpack('f',struct.pack('f',x))[0]
def model():
    rng=random.Random(781); worst=0.0; updates=[]
    for trial in range(200):
        n=2048; sc=[f32(rng.gauss(0,3)) for _ in range(n)]
        v=[[f32(rng.gauss(0,1)) for _ in range(4)] for _ in range(n)]
        mx=max(sc); probs=[f32(__import__('math').exp(f32(s-mx))) for s in sc]
        den=0.0
        for p in probs: den=f32(den+p)
        ref=[0.0]*4
        for s in range(n):
            w=f32(probs[s]/den)
            for i in range(4): ref[i]=f32(ref[i]+f32(v[s][i]*w))
        m=-1e6; den2=0.0; acc=[0.0]*4; up=0
        for s in range(n):
            if sc[s]>m:
                e=f32(__import__('math').exp(f32(m-sc[s]))); den2=f32(den2*e)
                acc=[f32(a*e) for a in acc]; m=sc[s]; up+=1
            p=f32(__import__('math').exp(f32(sc[s]-m))); den2=f32(den2+p)
            for i in range(4): acc[i]=f32(acc[i]+f32(v[s][i]*p))
        inv=f32(1.0/den2); out=[f32(a*inv) for a in acc]
        updates.append(up)
        rms=(sum(x*x for x in ref)/4)**0.5
        for i in range(4): worst=max(worst,abs(out[i]-ref[i])/rms)
    print(f"f32 model ctx2048 trials=200 max_rel_err={worst:.3e} max_updates median={statistics.median(updates)} max={max(updates)}")
def run(ctx,arm):
    ids=",".join((IDS128*((ctx//128)+1))[:ctx])
    r=subprocess.run(["taskset","-c","3",BIN,MODEL,"--ids",ids,"--gen","32",
                      "--vnni","auto","--attn",arm],capture_output=True,text=True,timeout=900)
    assert r.returncode==0,(arm,r.stdout[-800:],r.stderr[-800:])
    g=[ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    sha=hashlib.sha256(",".join(g).encode()).hexdigest()[:12]
    pp=float(re.search(r"prefill_tok_s=([\d.]+)",r.stdout).group(1))
    dec=float(re.search(r"decode_tok_s=([\d.]+)",r.stdout).group(1))
    print(f"  ctx{ctx} {arm} pp={pp:.2f} dec={dec:.2f} sha={sha} n={len(g)}",flush=True)
    return pp,dec,sha
def main():
    model()
    lock=open("/tmp/llm-rattle-quiet-bench.lock","w"); fcntl.flock(lock,fcntl.LOCK_EX)
    print("loadavg",open("/proc/loadavg").read().strip(),flush=True)
    rounds=int(os.environ.get("ROUNDS","5"))
    for ctx in (512,2048):
        rows=[]; shas={}
        for i in range(rounds):
            order=["simd","online"] if i%2==0 else ["online","simd"]
            res={a:run(ctx,a) for a in order}
            for a in order: shas.setdefault(a,set()).add(res[a][2])
            rows.append((res["online"][0]/res["simd"][0],res["online"][1]/res["simd"][1]))
            print(f"ctx{ctx} round{i} pp_ratio {rows[-1][0]:.4f} dec_ratio {rows[-1][1]:.4f} load {open('/proc/loadavg').read().split()[0]}",flush=True)
        for j,name in [(0,"pp"),(1,"dec")]:
            v=[r[j] for r in rows]
            print(f"ctx{ctx} {name} paired median {statistics.median(v):.4f} range {min(v):.4f}-{max(v):.4f} {[round(x,4) for x in v]}")
        print(f"ctx{ctx} shas {shas} equal={shas['simd']==shas['online'] and len(shas['simd'])==1}")
if __name__=="__main__": main()
