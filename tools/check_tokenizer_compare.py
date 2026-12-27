#!/usr/bin/env python3
"""s300 CI: tokenizer golden --compare plumbing (s275), no model.

Synthetic rows/golden files through golden_prep.load_golden +
compare_rows: exact self-compare passes; mismatch, missing,
extra, duplicate, malformed, wrong-schema, bool/negative ids
all fail. This pins the diff harness so when external
llama.cpp/HF golden ids land, a corrupt file cannot silently
pass. It does NOT verify our ids against any external source.
"""
import importlib.util, json, os, sys, tempfile
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec=importlib.util.spec_from_file_location(
    "golden_prep",os.path.join(ROOT,"fuzz-tokenizer","golden_prep.py"))
gp=importlib.util.module_from_spec(spec); spec.loader.exec_module(gp)
ROWS=[{"id":0,"our_ids":[1,2]},{"id":1,"our_ids":[]},
      {"id":2,"our_ids":[151643]}]
def write(td,name,lines):
    path=os.path.join(td,name)
    open(path,"w").write("".join(
        (l if isinstance(l,str) else json.dumps(l))+"\n" for l in lines))
    return path
def main():
    fails=[]
    def gate(label,cond):
        print(f"  {'PASS' if cond else 'FAIL'} {label}")
        if not cond: fails.append(label)
    with tempfile.TemporaryDirectory() as td:
        exact=[{"id":r["id"],"ids":r["our_ids"]} for r in ROWS]
        gold=gp.load_golden(write(td,"exact.jsonl",exact))
        gate("exact self-compare",gp.compare_rows(ROWS,gold)==([],[]))
        bad,_=gp.compare_rows(ROWS,gp.load_golden(write(td,"mm.jsonl",
            [{"id":0,"ids":[1,3]}]+exact[1:])))
        gate("mismatch detected",bad==[0])
        bad,_=gp.compare_rows(ROWS,gp.load_golden(
            write(td,"missing.jsonl",exact[:2])))
        gate("missing detected",bad==[2])
        _,extra=gp.compare_rows(ROWS,gp.load_golden(write(td,"extra.jsonl",
            exact+[{"id":9,"ids":[1]}])))
        gate("extra detected",extra==[9])
        for label,lines in [
            ("duplicate id",exact+[exact[0]]),
            ("malformed json",["{nope"]),
            ("wrong schema",[{"id":0,"our_ids":[1]}]),
            ("bool id",[{"id":True,"ids":[]}]),
            ("negative token",[{"id":0,"ids":[-1]}]),
            ("bool token",[{"id":0,"ids":[True]}]),
        ]:
            try:
                gp.load_golden(write(td,"bad.jsonl",lines)); ok=False
            except ValueError: ok=True
            gate(f"{label} rejected",ok)
    print("tokenizer-compare: "+("FAIL "+str(fails) if fails else "ALL PASS"))
    return 1 if fails else 0
if __name__=="__main__": sys.exit(main())
