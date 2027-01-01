import re,sys,statistics as st
def rd(f): return {int(m[0]):(float(m[1]),int(m[2])) for m in re.findall(r'score pos=(\d+) (?:tok=\d+ target=\d+ )?nll=([-\d.]+) top1=(\d+)',open(f).read())}
o=rd(sys.argv[1]); l=rd(sys.argv[2]); d=[l[i][0]-o[i][0] for i in sorted(o)]
print("n",len(d),"mean d",st.mean(d),"max|d|",max(map(abs,d)),"top1 agree",sum(o[i][1]==l[i][1] for i in o))
big=sorted(range(len(d)),key=lambda i:-abs(d[i]))[:5]; print("largest", [(i,round(d[i],3),o[i][0]) for i in big])
print("first10 |d|",[round(x,4) for x in d[:10]])
