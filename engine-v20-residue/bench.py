import subprocess,os,statistics,re
BIN=os.environ.get('BIN','/tmp/residue-combined/engine_residue'); M=os.path.expanduser('~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf')
IDS=','.join(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ids_pp128.txt')).read().split())
def run(mode):
 r=subprocess.run(['taskset','-c','3',BIN,M,'--ids',IDS,'--gen','128','--vnni',mode],capture_output=True,text=True)
 pp=re.search(r'prefill_tok_s=([\d.]+)',r.stdout); dec=re.search(r'decode_tok_s=([\d.]+)',r.stdout)
 load=re.search(r'load_s=([\d.]+)',r.stdout)
 print(mode,pp.group(1) if pp else '?',dec.group(1) if dec else '?','load',load.group(1) if load else '?',flush=True)
 return float(pp.group(1)),float(dec.group(1)),float(load.group(1))
print('loadavg',open('/proc/loadavg').read().strip())
rows=[]
for i in range(7):
 order=['off','auto'] if i%2==0 else ['auto','off']
 res={m:run(m) for m in order}
 rows.append((res['auto'][0]/res['off'][0],res['auto'][1]/res['off'][1],res['off'],res['auto']))
 print('round',i,'pp_ratio %.4f dec_ratio %.4f'%rows[-1][:2],flush=True)
print('loadavg',open('/proc/loadavg').read().strip())
for j,name in [(0,'pp'),(1,'dec')]:
 v=[r[j] for r in rows]; print(name,'median %.4f range %.4f-%.4f'%(statistics.median(v),min(v),max(v)))
print('off med pp/dec',statistics.median([r[2][0] for r in rows]),statistics.median([r[2][1] for r in rows]))
print('auto med pp/dec',statistics.median([r[3][0] for r in rows]),statistics.median([r[3][1] for r in rows]))
print('load med off/auto',statistics.median([r[2][2] for r in rows]),statistics.median([r[3][2] for r in rows]))
