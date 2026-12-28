#!/usr/bin/env python3
"""Header-only GGUF metadata/tensor dump (no weight load)."""
import struct,sys,collections,json
p=sys.argv[1]; f=open(p,'rb')
def rd(n):
    b=f.read(n); assert len(b)==n; return b
def u32(): return struct.unpack('<I',rd(4))[0]
def u64(): return struct.unpack('<Q',rd(8))[0]
def s():
    n=u64(); return rd(n).decode()
magic=rd(4); ver=u32(); nt=u64(); nkv=u64()
print('magic',magic,'version',ver,'tensors',nt,'kv',nkv)
TYPES={0:('u8','<B',1),1:('i8','<b',1),2:('u16','<H',2),3:('i16','<h',2),4:('u32','<I',4),5:('i32','<i',4),6:('f32','<f',4),7:('bool','<B',1),10:('u64','<Q',8),11:('i64','<q',8),12:('f64','<d',8)}
def val(t):
    if t==8: return s()
    if t==9:
        et=u32(); n=u64(); vals=[val(et) for _ in range(n)]
        return f'array[{TYPES.get(et,("str",))[0]}] len={n} first={vals[:3]}'
    name,fmt,sz=TYPES[t]; return struct.unpack(fmt,rd(sz))[0]
kv={}
for _ in range(nkv):
    k=s(); t=u32(); v=val(t); kv[k]=v
    if not k.startswith('tokenizer.'): print('kv',k,'=',v)
    else: print('kv',k,'=',str(v)[:120])
types=collections.Counter(); names=[]
for _ in range(nt):
    name=s(); nd=u32(); dims=[u64() for _ in range(nd)]; tt=u32(); off=u64()
    types[tt]+=1; names.append(name)
    if len(names)<=5 or 'output' in name or name in ('token_embd.weight','output_norm.weight'):
        print('tensor',name,dims,'type',tt,'off',off)
print('tensor_type_counts',dict(types))
print('first_tensors',names[:12]); print('last_tensors',names[-5:])
print('has_output_weight','output.weight' in names)
