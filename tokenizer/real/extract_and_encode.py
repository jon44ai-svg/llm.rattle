#!/usr/bin/env python3
"""Real Qwen3-0.6B GGUF tokenizer extraction + ChatML encode of Jon's
5 QA questions, using gguf_ref.py parser + tokenizer-encode/reference.py
BPE. Exports vocab/merges blob files for the existing Rattle binaries
and writes results.json. No downloads."""
import hashlib, json, os, sys, time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.expanduser("~/workspace/llm.rattle/loader/gguf"))
sys.path.insert(0, os.path.expanduser("~/workspace/llm-rattle-tier0/tokenizer-encode"))
import gguf_ref
from reference import ReferenceEncoder, UNI2BYTE, pretokenize

GGUF = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
KIND = {1:"normal",2:"unknown",3:"control",4:"user_defined",5:"unused",6:"byte"}

t0=time.perf_counter()
data = open(GGUF,"rb").read()
sha = hashlib.sha256(data).hexdigest()
g = gguf_ref.parse(data)
parse_s = time.perf_counter()-t0
md = g.metadata
tokens = md["tokenizer.ggml.tokens"]
merges_raw = md["tokenizer.ggml.merges"]
types = md["tokenizer.ggml.token_type"]
print(f"file {len(data)} B sha256={sha} parse={parse_s:.2f}s gguf_v{g.version} tensors={len(g.tensors)}")
for k in sorted(md):
    if k.startswith("tokenizer.") or k.startswith("general."):
        v=md[k]
        print(f"  {k} = <{len(v)} items>" if isinstance(v,list) else f"  {k} = {v!r}"[:300])
emb = [t for t in g.tensors if "embed" in t.name or "output" in t.name]
for t in emb: print(f"  tensor {t.name} {t.type_name} dims={t.dims}")

print(f"tokens={len(tokens)} merges={len(merges_raw)} token_type={len(types)}")
print("token_type counts:", {KIND.get(k,k):v for k,v in sorted(Counter(types).items())})
# merge format checks
bad=[m for m in merges_raw if m.count(" ")!=1]
print(f"merges not exactly one space: {len(bad)} {bad[:5]}")
merges=[tuple(m.split(" ")) for m in merges_raw]
print("first merges:", merges_raw[:5]); print("last merges:", merges_raw[-3:])
print("first tokens:", tokens[:10]); print("tokens[151640:]:", list(enumerate(tokens[151640:],151640)))
specials=[(i,t,KIND[types[i]]) for i,t in enumerate(tokens) if types[i] in (3,4)]
print(f"specials (control/user_defined) n={len(specials)}:")
for s in specials: print("   ",s)
for name in ["<|im_start|>","<|im_end|>","<|endoftext|>","<think>","</think>"]:
    hits=[(i,types[i]) for i,t in enumerate(tokens) if t==name]
    print(f"lookup {name!r}: {hits}")
dup_all = [s for s,c in Counter(tokens).items() if c>1]
dup_normal = [s for s,c in Counter(t for t,k in zip(tokens,types) if k in (1,2)).items() if c>1]
print(f"duplicate symbols all={len(dup_all)} {dup_all[:10]} normal/unknown={len(dup_normal)}")
sym_bytes=sum(len(t.encode()) for t in tokens); merge_bytes=sum(len(m.encode()) for m in merges_raw)
decoded_blob=sum(len(t) for t,k in zip(tokens,types) if k in (1,2))  # 1 raw byte per byte-uni char
print(f"symbol utf8 bytes total={sym_bytes} merges utf8 bytes={merge_bytes} decoded blob~{decoded_blob} "
      f"max symbol chars={max(len(t) for t in tokens)}")
assert not any("\n" in t or "\t" in t for t in tokens), "txt blob unsafe"
assert not any("\n" in m for m in merges_raw)

t0=time.perf_counter()
enc = ReferenceEncoder(tokens, types, merges)  # asserts dup normal, dup merge, halves+AB exist
build_s=time.perf_counter()-t0
print(f"ReferenceEncoder build ok in {build_s:.2f}s pair_rank={len(enc.pair_rank)} byte_id[:8]={enc.byte_id[:8]}")
im_start=tokens.index("<|im_start|>"); im_end=tokens.index("<|im_end|>")

qa=json.load(open(os.path.expanduser("~/workspace/llm-rattle-tier0/qa-bench/qa_questions.json")))
results=[]
for q in qa["questions"]:
    prompt=q["prompt"]
    ids=enc.assemble_chatml(im_start, im_end, SYSTEM, prompt, empty_think=True)
    rendered=(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{prompt}"
              f"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # full decode incl. specials as literal text
    out=bytearray()
    for i in ids:
        if types[i] in (3,4): out.extend(tokens[i].encode())
        elif types[i] in (1,2): out.extend(UNI2BYTE[c] for c in tokens[i])
        else: raise AssertionError((i,types[i]))
    rt = bytes(out).decode("utf-8")
    assert rt==rendered, (q["id"], rt, rendered)
    qids=enc.encode(prompt)
    assert enc.decode_bytes(qids)==prompt.encode()
    print(f"\n{q['id']}: {prompt!r}")
    print(f"  pretokenize={pretokenize(prompt)}")
    print(f"  question ids ({len(qids)}): {qids}")
    print(f"  chatml ids ({len(ids)}): {ids}")
    print(f"  pieces: {[tokens[i] for i in ids]}")
    print(f"  roundtrip exact: True")
    # <think>/</think> are user_defined specials (151667/151668) in the
    # real file: template literal tokenizes to special ids + 271 (\n\n),
    # NOT ordinary BPE pieces. This is the engine variant.
    think_s=tokens.index("<think>"); think_e=tokens.index("</think>")
    ids_special=ids[:-6]+[think_s]+enc.encode("\n\n")+[think_e]+enc.encode("\n\n")
    assert enc.encode("\n\n")==[271]
    print(f"  chatml ids special-think ({len(ids_special)}): {ids_special}")
    results.append({"id":q["id"],"prompt":prompt,"question_ids":qids,
                    "chatml_ids":ids,"chatml_ids_special_think":ids_special,
                    "rendered":rendered,"roundtrip_exact":True})

# extra probes
for probe in ["<think>","</think>","<think>\n\n</think>\n\n","system\n","user\n","assistant\n","\n"]:
    print(f"probe {probe!r} -> {enc.encode(probe)} {[tokens[i] for i in enc.encode(probe)]}")

# export blobs for existing Rattle binaries (txt shape they already parse)
with open(os.path.join(HERE,"vocab.txt"),"w",encoding="utf-8") as f:
    for k,t in zip(types,tokens): f.write(f"{k}\t{t}\n")
with open(os.path.join(HERE,"merges.txt"),"w",encoding="utf-8") as f:
    for m in merges_raw: f.write(m+"\n")
with open(os.path.join(HERE,"texts.hex"),"w") as f:
    for r in results: f.write(r["prompt"].encode().hex()+"\n")
# binary blob v1 (proposed loader hand-off): magic, counts, type bytes, offsets+bytes
import struct
with open(os.path.join(HERE,"vocab.blob"),"wb") as f:
    f.write(b"TOK1"); f.write(struct.pack("<III",len(tokens),len(merges_raw),sym_bytes+merge_bytes))
    f.write(bytes(types))
    off=0
    for t in tokens+merges_raw:
        b=t.encode(); f.write(struct.pack("<I",len(b))); f.write(b)
for fn in ["vocab.txt","merges.txt","texts.hex","vocab.blob"]:
    p=os.path.join(HERE,fn); print(fn, os.path.getsize(p))

meta={k:(f"<{len(v)} items>" if isinstance(v,list) else v) for k,v in md.items()
      if k.startswith(("tokenizer.","general."))}
json.dump({"gguf":GGUF,"size":len(data),"sha256":sha,"metadata":meta,
  "vocab":len(tokens),"merges":len(merges_raw),
  "token_type_counts":{KIND.get(k,str(k)):v for k,v in sorted(Counter(types).items())},
  "specials":[{"id":i,"token":t,"kind":k} for i,t,k in specials],
  "im_start":im_start,"im_end":im_end,"system":SYSTEM,"results":results},
  open(os.path.join(HERE,"results.json"),"w"),indent=1,ensure_ascii=False)
print("\nwrote results.json vocab.txt merges.txt texts.hex vocab.blob")
