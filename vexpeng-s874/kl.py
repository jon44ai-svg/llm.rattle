#!/usr/bin/env python3
"""s874 KL: build --score full-logits dump copy (s685 transform shape),
run off vs --vexp on alice ids pos16..47, exact KL both ways."""
import ast,math,os,pathlib,shutil,subprocess,sys
ROOT=pathlib.Path(__file__).parent.parent
s=(ROOT/"engine-v20-residue/engine.rt").read_text()
anchor='''                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
'''
assert s.count(anchor)==1
fmt16=" ".join(["{:.6}"]*16); args16=", ".join(f"logits[base + {i}]" for i in range(16))
dump=anchor+f'''                if pos >= 16 && pos <= 47 {{
                    println!("klpos pos={{}} lse={{:.6}} mx={{:.6}} vocab={{}}", pos, mx + denom.ln(), mx, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}", pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base, logits[base]);
                        base += 1;
                    }}
                }}
'''
dst=pathlib.Path("/tmp/vexpeng-s874-kl/src")
if dst.exists(): shutil.rmtree(dst.parent)
shutil.copytree(ROOT/"engine-v20-residue",dst,ignore=shutil.ignore_patterns("*.log","__pycache__"))
(dst/"engine.rt").write_text(s.replace(anchor,dump))
env=dict(os.environ,OUT="/tmp/vexpeng-s874-kl/out")
subprocess.run([sys.executable,"build.py"],cwd=dst,env=env,check=True,capture_output=True,text=True)
BIN="/tmp/vexpeng-s874-kl/out/engine_residue"
MODEL=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS=ast.literal_eval((ROOT/"archive/quality-kl/ggml_ids.txt").read_text())
def arm(vexp,extra=[]):
    args=["taskset","-c","3",BIN,MODEL,"--score"]+(["--vexp"] if vexp else [])+extra+[",".join(map(str,IDS[:49])),"1"]
    r=subprocess.run(args,capture_output=True,text=True,timeout=900)
    assert r.returncode==0,(r.returncode,r.stdout[-400:],r.stderr[-400:])
    pos={}
    for ln in r.stdout.splitlines():
        t=ln.split()
        if t and t[0] in ("L","L1"):
            pos.setdefault(int(t[1]),{})[int(t[2])]=[float(x) for x in t[3:]]
    out={}
    for p,d in pos.items():
        v=[]
        for b in sorted(d): v+=d[b]
        out[p]=v
    return out
off,on,w=arm(False),arm(True),arm(False,["--attn","w"])
assert sorted(off)==list(range(16,48)) and sorted(on)==list(range(16,48)),(sorted(off),sorted(on))
def logp(v):
    m=max(v); lse=m+math.log(sum(math.exp(x-m) for x in v)); return [x-lse for x in v]
kls=[];klr=[];top1=0;maxd=0
for p in range(16,48):
    a,b=logp(off[p]),logp(on[p]); assert len(a)==len(b)
    kls.append(sum(math.exp(x)*(x-y) for x,y in zip(a,b)))
    klr.append(sum(math.exp(y)*(y-x) for x,y in zip(a,b)))
    top1+= max(range(len(a)),key=lambda i:a[i])==max(range(len(b)),key=lambda i:b[i])
    maxd=max(maxd,max(abs(x-y) for x,y in zip(a,b)))
print(f"KL(off||vexp) mean={sum(kls)/len(kls):.3e} max={max(kls):.3e}")
print(f"KL(vexp||off) mean={sum(klr)/len(klr):.3e} max={max(klr):.3e}")
print(f"top1 {top1}/32 max|dlogp|={maxd:.3e} vocab={len(off[16])}")

# perturbation baseline: existing numeric variant --attn w vs simd
klw=[];topw=0
for p in range(16,48):
    a,b=logp(off[p]),logp(w[p])
    klw.append(sum(math.exp(x)*(x-y) for x,y in zip(a,b)))
    topw+= max(range(len(a)),key=lambda i:a[i])==max(range(len(b)),key=lambda i:b[i])
print(f"KL(off-simd||off-w) mean={sum(klw)/len(klw):.3e} max={max(klw):.3e} top1 {topw}/32")
