#!/usr/bin/env python3
"""s275 tokenizer golden prep: export OUR ids for external diff.

Writes JSONL {id, text_hex, our_ids} for curated (s207) + seeded
fuzz subset, plus manifest (model sha, counts, corpus sha256).
--compare FILE diffs an external golden JSONL ({id, ids} per line,
e.g. from llama.cpp/HF when available) id-for-id; exit 1 on any
mismatch/missing. No external ids are invented here: until a
golden file exists this only pins our side deterministically.
Self-checks: roundtrip exact, deterministic, no special ids."""
import argparse, hashlib, json, os, random, sys
HERE=os.path.dirname(os.path.abspath(__file__)); ROOT=os.path.dirname(HERE)
sys.path.insert(0,os.path.join(ROOT,"loader","gguf"))
sys.path.insert(0,os.path.join(ROOT,"tokenizer","encode"))
sys.path.insert(0,HERE)
import gguf_ref
from reference import ReferenceEncoder
from fuzz_roundtrip import CURATED, fuzz_corpus, MODEL_SHA
def load_golden(path):
    """External golden {id, ids} JSONL, strictly validated.

    Duplicate/missing-field/non-int ids are errors, never
    last-wins: a corrupt golden must not silently pass s275.
    """
    gold={}
    for n,line in enumerate(open(path),1):
        if not line.strip(): continue
        try: row=json.loads(line)
        except Exception as e: raise ValueError(f"{path}:{n}: {e}")
        if not isinstance(row,dict) or set(row)!={"id","ids"}:
            raise ValueError(f"{path}:{n}: want exactly {{id, ids}}")
        i,ids=row["id"],row["ids"]
        if type(i) is not int or i<0:
            raise ValueError(f"{path}:{n}: bad id {i!r}")
        if i in gold:
            raise ValueError(f"{path}:{n}: duplicate id {i}")
        if not isinstance(ids,list) or any(type(x) is not int or x<0 for x in ids):
            raise ValueError(f"{path}:{n}: bad ids {ids!r:.80}")
        gold[i]=ids
    return gold

def compare_rows(rows,gold):
    """Ids whose golden entry is missing or differs, plus extras."""
    bad=[r["id"] for r in rows if gold.get(r["id"])!=r["our_ids"]]
    extra=sorted(set(gold)-{r["id"] for r in rows})
    return bad,extra

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",default=os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf"))
    ap.add_argument("--out",default="/tmp/tokenizer-golden/ours.jsonl")
    ap.add_argument("--compare",default=None,help="external golden JSONL {id,ids}")
    ap.add_argument("--fuzz-n",type=int,default=500)
    a=ap.parse_args()
    data=open(a.model,"rb").read()
    assert hashlib.sha256(data).hexdigest()==MODEL_SHA,"model sha mismatch"
    g=gguf_ref.parse(data)
    tokens=g.metadata["tokenizer.ggml.tokens"]; types=g.metadata["tokenizer.ggml.token_type"]
    merges=[tuple(m.split(" ")) for m in g.metadata["tokenizer.ggml.merges"]]
    enc=ReferenceEncoder(tokens,types,merges)
    texts=[("curated",t) for t in CURATED]+[("fuzz207",t) for t in fuzz_corpus(random.Random(207),a.fuzz_n)]
    rows=[]; fails=0
    for i,(src,t) in enumerate(texts):
        ids=enc.encode(t)
        if enc.decode_bytes(ids)!=t.encode() or enc.encode(t)!=ids: fails+=1
        if any(types[x] not in (1,2) for x in ids): fails+=1  # normal/unknown only
        rows.append({"id":i,"source":src,"text_hex":t.encode().hex(),"our_ids":ids})
    os.makedirs(os.path.dirname(a.out),exist_ok=True)
    blob="\n".join(json.dumps(r) for r in rows)+"\n"
    open(a.out,"w").write(blob)
    manifest={"model_sha256":MODEL_SHA,"rows":len(rows),"curated":len(CURATED),
              "fuzz":a.fuzz_n,"corpus_sha256":hashlib.sha256(blob.encode()).hexdigest(),
              "selfcheck_fails":fails,"external_golden":"pending llama.cpp/HF ids"}
    open(a.out+".manifest.json","w").write(json.dumps(manifest,indent=1)+"\n")
    print(json.dumps(manifest))
    if fails: return 1
    if a.compare:
        try: gold=load_golden(a.compare)
        except (OSError,ValueError) as e:
            print(f"compare: invalid golden: {e}"); return 1
        bad,extra=compare_rows(rows,gold)
        print(f"compare: {len(rows)-len(bad)}/{len(rows)} exact, "
              f"mismatches={bad[:20]} extra={extra[:20]}")
        return 1 if bad or extra else 0
    return 0
if __name__=="__main__": sys.exit(main())
