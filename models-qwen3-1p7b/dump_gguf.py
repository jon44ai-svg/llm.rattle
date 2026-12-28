#!/usr/bin/env python3
"""s167 GGUF header dump (no gguf lib on VM): metadata KV
(scalars + array lengths, token arrays summarised) and
tensor census (name/dims/type). Usage: dump_gguf.py FILE"""
import struct, sys, collections, json

TYPES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",
         8:"Q8_0",9:"Q8_1",10:"Q2_K",11:"Q3_K",12:"Q4_K",
         13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",
         17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",
         21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",24:"I8",25:"I16",
         26:"I32",27:"I64",28:"F64",29:"IQ1_M",30:"BF16"}
SCALAR = {0:("<B",1),1:("<b",1),2:("<H",2),3:("<h",2),
          4:("<I",4),5:("<i",4),6:("<f",4),7:("<B",1),
          10:("<Q",8),11:("<q",8),12:("<d",8)}

def main(path):
    with open(path,"rb") as f:
        data = f.read(64*1024*1024)  # header+metadata only
    assert data[:4] == b"GGUF", data[:4]
    off = 4
    def u32():
        nonlocal off; v = struct.unpack_from("<I",data,off)[0]; off+=4; return v
    def u64():
        nonlocal off; v = struct.unpack_from("<Q",data,off)[0]; off+=8; return v
    def s():
        nonlocal off; n = u64(); v = data[off:off+n].decode("utf-8","replace"); off+=n; return v
    def val(t):
        nonlocal off
        if t in SCALAR:
            fmt,n = SCALAR[t]; v = struct.unpack_from(fmt,data,off)[0]; off+=n; return v
        if t == 8: return s()
        if t == 9:
            et = u32(); n = u64()
            if et == 8:
                first = []
                for i in range(n):
                    x = s()
                    if i < 3: first.append(x)
                return {"array":"str","len":n,"first":first}
            if et in SCALAR:
                fmt,sz = SCALAR[et]
                vals = [struct.unpack_from(fmt,data,off+i*sz)[0]
                        for i in range(min(n,5))]
                off += n*sz
                return {"array":et,"len":n,"first":vals}
            raise ValueError(f"array elem type {et}")
        raise ValueError(f"kv type {t}")
    version = u32(); n_tensors = u64(); n_kv = u64()
    print(f"gguf_version={version} n_tensors={n_tensors} n_kv={n_kv}")
    meta = {}
    for _ in range(n_kv):
        k = s(); t = u32(); meta[k] = val(t)
    for k in sorted(meta):
        v = meta[k]
        if isinstance(v,str) and len(v) > 200: v = v[:200]+"..."
        print(f"meta {k} = {json.dumps(v,ensure_ascii=False)}")
    census = collections.Counter(); tensors = []
    for _ in range(n_tensors):
        name = s(); nd = u32()
        dims = [u64() for _ in range(nd)]
        tid = u32(); offset = u64()
        census[TYPES.get(tid,str(tid))] += 1
        tensors.append((name,dims,TYPES.get(tid,str(tid)),offset))
    print("tensor_type_census", dict(census))
    for name,dims,tn,offset in tensors:
        if name in ("token_embd.weight","output.weight",
                    "output_norm.weight") or name.startswith("blk.0.") \
           or name.startswith("blk.27."):
            print(f"tensor {name} dims={dims} type={tn} offset={offset}")
    print(f"header_end_offset={off}")

if __name__ == "__main__":
    main(sys.argv[1])
