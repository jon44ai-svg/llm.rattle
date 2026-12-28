#!/usr/bin/env python3
"""s168 [VM t1] pp128/gen128 engine-v20-vnni vs ggml b13368,
3 interleaved rounds, paired. RAM gate per leg:
MemAvailable >= file+1GiB else abort leg + record."""
import subprocess,os,re,statistics,sys,time
MODEL=os.path.expanduser('~/workspace/models/Qwen3-4B-Q4_K_M.gguf')
BIN='/tmp/s168-engine/engine_v20vnni'
GGML=os.path.expanduser('~/workspace/llm-test-vm/llama-b13368/llama-b13368/llama-bench')
IDS=','.join(open(os.path.expanduser('~/workspace/llm-rattle-s168/engine-v20-vnni/ids_pp128.txt')).read().split())
GATE=os.path.getsize(MODEL)+1024**3
def avail():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable:'): return int(l.split()[1])*1024
def leg(name,cmd,parse):
    a=avail(); print(f'leg {name} MemAvailable={a} gate={GATE} pass={a>=GATE}',flush=True)
    if a<GATE: return None
    t=time.time()
    r=subprocess.run(['python3','/tmp/run_rss.py','taskset','-c','3']+cmd,capture_output=True,text=True,timeout=1800)
    print(r.stdout[-3000:]); print('\n'.join(l for l in r.stderr.splitlines() if 'RSS_MAX' in l))
    print(name,'rc',r.returncode,'wall',round(time.time()-t,1),flush=True)
    return parse(r.stdout)
def parse_engine(out):
    pp=re.search(r'prefill_tok_s=([\d.]+)',out); dec=re.search(r'decode_tok_s=([\d.]+)',out)
    return (float(pp.group(1)),float(dec.group(1))) if pp and dec else None
def parse_ggml(out):
    # llama-bench markdown rows: | model | size | params | backend | threads | test | t/s |
    pp=dec=None
    for l in out.splitlines():
        m=re.search(r'\|\s*(pp128|tg128)\s*\|\s*([\d.]+)',l)
        if m:
            if m.group(1)=='pp128': pp=float(m.group(2))
            else: dec=float(m.group(2))
    return (pp,dec) if pp and dec else None
rows=[]
for i in range(3):
    order=[('engine',[BIN,MODEL,'--ids',IDS,'--gen','128','--vnni','off'],parse_engine),
           ('ggml',[GGML,'-m',MODEL,'-p','128','-n','128','-t','1','-r','1'],parse_ggml)]
    if i%2: order.reverse()
    res={n:leg(n,c,p) for n,c,p in order}
    print('round',i,res,flush=True); rows.append(res)
ok=[r for r in rows if r['engine'] and r['ggml']]
print('paired_rounds',len(ok))
if ok:
    for j,nm in [(0,'pp'),(1,'dec')]:
        ratios=[r['engine'][j]/r['ggml'][j] for r in ok]
        print(nm,'engine_med',statistics.median([r['engine'][j] for r in ok]),
              'ggml_med',statistics.median([r['ggml'][j] for r in ok]),
              'paired_med %.4f'%statistics.median(ratios),'range',min(ratios),max(ratios))
