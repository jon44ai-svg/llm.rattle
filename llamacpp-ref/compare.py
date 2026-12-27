#!/usr/bin/env python3
"""s81/s82: engine-v17 vs llama.cpp greedy + top-5 logits on fixed prompts.

Runs `ENGINE MODEL --ids ... --gen N --debug` and `ref_greedy MODEL ids N T`
(ref_greedy.cpp, libllama), feeding llama.cpp the exact prompt ids the engine
printed. Reports per prompt: greedy match length, first divergence, top-1
agreement per step, and top-5 logit differences on ids both list.
Usage: python3 -I compare.py ENGINE REF MODEL GEN THREADS OUT.json
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

PROMPTS = [
    "What is the capital of France?",
    "Who is the current president of the United States?",
    "What is the difference between JavaScript and TypeScript?",
    "What is today's date in dd-mm-yyyy format?",
    "What is the square root of i?",
    "Write a haiku about winter.",
    "Explain how a hash table works in two sentences.",
    "List three prime numbers greater than 100.",
]
TOP = re.compile(r"^top5 pos=(\d+) (.*)$")
GEN = re.compile(r"^gen (\d+) (\d+)$")


def parse(text):
    tops, gens, prompt = {}, [], None
    for line in text.splitlines():
        if line.startswith("prompt_ids "):
            prompt = [int(x) for x in line.split()[1].split(",")]
        elif (m := TOP.match(line)):
            tops[int(m[1])] = [(int(a), float(b)) for a, b in (p.split(":") for p in m[2].split())]
        elif (m := GEN.match(line)):
            gens.append(int(m[2]))
    return prompt, tops, gens


def run(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, check=True,
                          env={**os.environ, **(env or {})}).stdout


# llama.cpp against itself: default (flash auto, f16 KV) vs flash off + f32 KV.
# This is the numeric noise floor the engine's differences are judged against.
ALT = {"REF_FLASH": "0", "REF_KV_F32": "1"}


def compare_one(engine, ref, model, gen, threads, prompt=None, ids=None, alt=False):
    args = ["--prompt", prompt] if prompt is not None else ["--ids", ",".join(map(str, ids))]
    e_prompt, e_top, e_gen = parse(run([engine, model, *args, "--gen", str(gen), "--debug"]))
    ids = e_prompt
    if alt:  # replace the engine side by llama.cpp in its alternative configuration
        _, e_top, e_gen = parse(run([ref, model, ",".join(map(str, ids)), str(gen), str(threads)], ALT))
    _, r_top, r_gen = parse(run([ref, model, ",".join(map(str, ids)), str(gen), str(threads)]))
    n = min(len(e_gen), len(r_gen))
    match = next((i for i in range(n) if e_gen[i] != r_gen[i]), n)
    # compare logits only along the shared trajectory (positions before divergence + the divergent step)
    steps = []
    for k, pos in enumerate(sorted(set(e_top) & set(r_top))):
        if k > match:
            break
        e, r = dict(e_top[pos]), dict(r_top[pos])
        shared = sorted(set(e) & set(r))
        steps.append({"pos": pos, "top1_same": e_top[pos][0][0] == r_top[pos][0][0],
                      "overlap5": len(shared),
                      "max_abs_dlogit_shared": max(abs(e[i] - r[i]) for i in shared) if shared else None,
                      "top1_margin_ref": r_top[pos][0][1] - r_top[pos][1][1]})
    return {"prompt": prompt, "prompt_len": len(ids), "gen_engine": len(e_gen), "gen_ref": len(r_gen),
            "greedy_match": match, "full_match": match == n and len(e_gen) == len(r_gen),
            "diverge_at": None if match == n else {"step": match, "engine": e_gen[match], "ref": r_gen[match],
                                                     "ref_margin": steps[-1]["top1_margin_ref"] if steps else None},
            "steps_compared": len(steps),
            "top1_agree": sum(s["top1_same"] for s in steps),
            "mean_overlap5": sum(s["overlap5"] for s in steps) / max(len(steps), 1),
            "max_abs_dlogit": max((s["max_abs_dlogit_shared"] or 0) for s in steps) if steps else None,
            "engine_gen": e_gen, "ref_gen": r_gen}


def main():
    engine, ref, model, gen, threads, out = sys.argv[1:7]
    gen, threads = int(gen), int(threads)
    res = [compare_one(engine, ref, model, gen, threads, prompt=p) for p in PROMPTS]
    base = [compare_one(engine, ref, model, gen, threads, prompt=p, alt=True) for p in PROMPTS]
    json.dump({"engine_vs_llamacpp": res, "llamacpp_vs_llamacpp_alt": base}, open(out, "w"), indent=1)
    def summary(rs):
        return {"prompts": len(rs), "full_matches": sum(r["full_match"] for r in rs),
                "matched_tokens": sum(r["greedy_match"] for r in rs),
                "top1_agree": sum(r["top1_agree"] for r in rs), "steps": sum(r["steps_compared"] for r in rs),
                "max_abs_dlogit": max(r["max_abs_dlogit"] for r in rs),
                "median_max_abs_dlogit": sorted(r["max_abs_dlogit"] for r in rs)[len(rs) // 2]}
    print("SUMMARY engine vs llama.cpp:", summary(res))
    print("SUMMARY llama.cpp vs itself (flash off, f32 KV):", summary(base))
    for label, rs in (("engine", res), ("llama.cpp alt", base)):
      print(f"-- {label} vs llama.cpp default")
      for r in rs:
        d = r["diverge_at"]
        print("  " + f"{r['greedy_match']:>3}/{min(r['gen_engine'], r['gen_ref'])} match"
              f"  top1 {r['top1_agree']}/{r['steps_compared']}  overlap5 {r['mean_overlap5']:.2f}"
              f"  max|dlogit| {r['max_abs_dlogit']:.3f}"
              + (f"  diverge step {d['step']} eng {d['engine']} ref {d['ref']} ref_margin {d['ref_margin']:.3f}" if d else "")
              + f"  | {r['prompt']}")


if __name__ == "__main__":
    main()
