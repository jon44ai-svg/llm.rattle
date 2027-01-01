import re,sys,json,math
import os; R=os.environ.get('REPO', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
def top(f):
    out=[]
    for blk in open(f).read().split('PROMPT: ')[1:]:
        ids=re.search(r'prompt_ids ([\d,]+)',blk).group(1)
        t=[(int(a),float(b)) for a,b in re.findall(r'(\d+):([-\d.]+)',re.search(r'top20 pos=\d+ (.*)',blk).group(1))]
        out.append((ids,t))
    return out
o=top(R+'/bench-logits-diff/ours.txt')
for tag in ['def','f32']:
    l=top(f''+R+'/bench-llama-ref/out/s166-'+{'def':'default','f32':'kvf32-nofa'}[tag]+'.txt'); print('== s166',tag)
    for (oi,ot),(li,lt) in zip(o,l):
        od=dict(ot); ld=dict(lt); com=set(od)&set(ld)
        mo=sum(od[k] for k in com)/len(com); ml=sum(ld[k] for k in com)/len(com)
        d=[abs((od[k]-mo)-(ld[k]-ml)) for k in com]
        print(' ids_eq',oi==li,'top1',ot[0][0],lt[0][0],'gap',round(ot[0][1]-ot[1][1],3),round(lt[0][1]-lt[1][1],3),'overlap',len(com),'max|d|',round(max(d),4),'mean|d|',round(sum(d)/len(d),4),'raw top1 d',round(lt[0][1]-ot[0][1],4))
ours=json.load(open(R+'/bench-llama-match/ours.json'))
for tag in ['def','f32']:
    blks=open(f''+R+'/bench-llama-ref/out/s165-'+{'def':'default','f32':'kvf32-nofa'}[tag]+'.txt').read().split('PROMPT: ')[1:]; print('== s165',tag)
    for o_,b in zip(ours,blks):
        pi=[int(x) for x in re.search(r'prompt_ids ([\d,]+)',b).group(1).split(',')]
        g=[int(x) for x in re.search(r'gen_ids ([\d,]+)',b).group(1).split(',')]
        og=o_['gen_ids']; k=0
        while k<min(len(g),len(og)) and g[k]==og[k]: k+=1
        print(' prompt_ids_eq',pi==o_['prompt_ids'],len(pi),'common_prefix',k,'/',min(len(g),len(og)),'first_div',None if k==min(len(g),len(og)) else k, re.search(r'first_eog_at=(-?\d+)',b).group(1))
