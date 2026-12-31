#!/usr/bin/env python3
"""Paired MMLU-Pro letter-scoring metrics (s742 final pod).

Inputs: frozen prompts.jsonl (mmlu_subset.py), candidate
scores.jsonl (engine --score-batch), ggml scores.jsonl (pod
script: {qid, letter_logits[10], ...}). Paired set = qids in
all three (order = prompts order). Metrics: accuracy each,
paired diff, discordant b/c (b = candidate right & ggml wrong,
c = candidate wrong & ggml right), McNemar exact two-sided,
Wilson 95% CIs, agreement + Cohen kappa on chosen letter,
letter KL candidate||ggml and ggml||candidate (softmax over
the 10 letters), per-category counts only (n, cand correct,
ggml correct -- no per-category rate claims at n<=11).

NON-COMPARABILITY: subset (n<=100, stratified), letter-logit
scoring, no chain-of-thought, enable_thinking false. NOT
comparable to published MMLU-Pro numbers; the claim is
candidate-vs-ggml parity on identical frozen prompts only.
"""
import argparse
import json
import math
import sys
from collections import Counter

NON_COMPARABILITY = (
    "Not comparable to published MMLU-Pro results: stratified "
    "subset (n<=100), single-letter logit scoring, no "
    "chain-of-thought, thinking disabled. Claim is "
    "candidate-vs-ggml parity on identical frozen prompts only.")


def load_jsonl(path):
    return [json.loads(x) for x in open(path) if x.strip()]


def wilson(k, n, z=1.959964):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - m), min(1.0, c + m)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def softmax10(logits):
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    s = sum(e)
    return [x / s for x in e]


def kl(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q)
               if pi > 0)


def chosen(letter_logits):
    return max(range(10), key=lambda i: (letter_logits[i], -i))


def metrics(prompts, cand_rows, ggml_rows):
    cand = {r["qid"]: r for r in cand_rows}
    ggml = {r["qid"]: r for r in ggml_rows}
    paired = [p for p in prompts
              if p["qid"] in cand and p["qid"] in ggml]
    if not paired:
        raise RuntimeError("no paired qids across prompts/cand/ggml")
    n = len(paired)
    cand_ok = ggml_ok = agree = 0
    b = c = 0
    kl_cg = kl_gc = 0.0
    cand_choices, ggml_choices = [], []
    per_cat = {}
    for p in paired:
        qid, ans = p["qid"], p["answer_index"]
        cl = cand[qid]["letter_logits"]
        gl = ggml[qid]["letter_logits"]
        assert len(cl) == 10 and len(gl) == 10, qid
        cc, gc = chosen(cl), chosen(gl)
        cand_choices.append(cc)
        ggml_choices.append(gc)
        co, go = cc == ans, gc == ans
        cand_ok += co
        ggml_ok += go
        agree += cc == gc
        if co and not go:
            b += 1
        if go and not co:
            c += 1
        pc, pg = softmax10(cl), softmax10(gl)
        kl_cg += kl(pc, pg)
        kl_gc += kl(pg, pc)
        cat = per_cat.setdefault(
            p["category"], {"n": 0, "cand_correct": 0,
                            "ggml_correct": 0})
        cat["n"] += 1
        cat["cand_correct"] += co
        cat["ggml_correct"] += go
    # Cohen kappa on chosen letters.
    po = agree / n
    cc_count, gc_count = Counter(cand_choices), Counter(ggml_choices)
    pe = sum(cc_count[i] / n * gc_count[i] / n for i in range(10))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return {
        "n_paired": n,
        "n_prompts": len(prompts),
        "cand_accuracy": cand_ok / n,
        "ggml_accuracy": ggml_ok / n,
        "paired_diff_cand_minus_ggml": (cand_ok - ggml_ok) / n,
        "cand_correct": cand_ok,
        "ggml_correct": ggml_ok,
        "discordant_b_cand_right_ggml_wrong": b,
        "discordant_c_cand_wrong_ggml_right": c,
        "mcnemar_exact_p": mcnemar_exact(b, c),
        "wilson95_cand": wilson(cand_ok, n),
        "wilson95_ggml": wilson(ggml_ok, n),
        "letter_agreement": po,
        "cohen_kappa": kappa,
        "letter_kl_cand_ggml_mean": kl_cg / n,
        "letter_kl_ggml_cand_mean": kl_gc / n,
        "per_category_counts": per_cat,
        "non_comparability": NON_COMPARABILITY,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--ggml", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    m = metrics(load_jsonl(a.prompts), load_jsonl(a.cand),
                load_jsonl(a.ggml))
    text = json.dumps(m, indent=1)
    print(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
