#!/usr/bin/env python3
"""MMLU-Pro frozen subset for Qwen4 final pod (s742).

Dataset pin: TIGER-Lab/MMLU-Pro rev
b189ec765aa7ed75c8acfea42df31fdae71f97be, file
data/test-00000-of-00001.parquet, 4,144,185 B, sha256
0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8
(MIT, ungated). Eligibility: exactly 10 options, answer_index
0-9, nonempty question/options, question+options chars <=1500,
tokenized prompt <=512 (replace-next: skip, take next in hash
order). Allocation n=100 below; per-category sort by
sha256("mmlu-pro-qwen4-v1|20270101|"+qid); smooth weighted
round-robin interleave so prefixes 50/75/100 are nested.

Prompt (user message, exact):
  Answer the following multiple-choice question about {category}.
  Respond with only the letter of the correct answer.

  Question: {question}
  Options:
  A. ...
  ...
  J. ...
Chat template via ggml /apply-template (enable_thinking false),
append "Answer:", tokenize once, freeze prompts.jsonl
{qid, category, answer_index, ids, letter_ids, prompt_sha256}.
Letter ids space-prefixed, asserted detokenize " A".." J";
suffix ids [15666, 25] asserted at prompt tail.

Pod CLI: mmlu_subset.py --parquet FILE --server URL
  --out prompts.jsonl --meta subset.json
Unit tests inject rows + a fake tokenizer (test_mmlu.py).
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

DATASET = {
    "repo": "TIGER-Lab/MMLU-Pro",
    "rev": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "file": "data/test-00000-of-00001.parquet",
    "bytes": 4144185,
    "sha256": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e"
              "9ba06c1ecb9ad8",
    "license": "MIT",
}
ALLOC = [  # (dataset category, n) -- sums to 100
    ("math", 11), ("physics", 11), ("chemistry", 9), ("law", 9),
    ("engineering", 8), ("other", 8), ("economics", 7),
    ("health", 7), ("psychology", 7), ("business", 7),
    ("biology", 6), ("philosophy", 4), ("computer science", 3),
    ("history", 3),
]
LETTER_IDS = [357, 417, 351, 414, 458, 426, 469, 462, 353, 604]
SUFFIX_IDS = [15666, 25]
MAX_CHARS = 1500
MAX_TOKENS = 512
SEED = "mmlu-pro-qwen4-v1|20270101|"


def qid_of(row):
    return str(row["question_id"])


def eligible_static(row):
    opts = row.get("options") or []
    if len(opts) != 10:
        return False
    ai = row.get("answer_index")
    if not isinstance(ai, int) or not 0 <= ai <= 9:
        return False
    q = (row.get("question") or "").strip()
    if not q or any(not (o or "").strip() for o in opts):
        return False
    chars = len(row["question"]) + sum(len(o) for o in opts)
    return chars <= MAX_CHARS


def user_message(row):
    lines = [f"{chr(65 + i)}. {o}"
             for i, o in enumerate(row["options"])]
    return ("Answer the following multiple-choice question about "
            f"{row['category']}. Respond with only the letter of "
            f"the correct answer.\n\nQuestion: {row['question']}\n"
            "Options:\n" + "\n".join(lines))


def sort_key(row):
    return hashlib.sha256((SEED + qid_of(row)).encode()).hexdigest()


def select(rows, tokenize):
    """tokenize(user_msg) -> ids list. Returns frozen prompt rows
    in smooth-weighted-round-robin interleave order (nested
    prefixes). Raises if a category cannot fill its allocation."""
    by_cat = {}
    for row in rows:
        if eligible_static(row):
            by_cat.setdefault(row["category"], []).append(row)
    picked = {}  # category -> [frozen rows in hash order]
    stats = {}
    for cat, want in ALLOC:
        cands = sorted(by_cat.get(cat, []), key=sort_key)
        got, tried, too_long = [], 0, 0
        for row in cands:
            if len(got) >= want:
                break
            tried += 1
            ids = tokenize(user_message(row))
            if len(ids) > MAX_TOKENS:
                too_long += 1
                continue  # replace-next
            got.append({
                "qid": qid_of(row),
                "category": cat,
                "answer_index": row["answer_index"],
                "ids": ids,
                "letter_ids": LETTER_IDS,
                "n_prompt": len(ids),
                "prompt_sha256": hashlib.sha256(
                    json.dumps(ids).encode()).hexdigest(),
            })
        if len(got) < want:
            raise RuntimeError(
                f"category {cat}: only {len(got)}/{want} eligible "
                f"(tried {tried}, tokenized>{MAX_TOKENS}: {too_long})")
        picked[cat] = got
        stats[cat] = {"want": want, "candidates": len(cands),
                      "tried": tried, "too_long": too_long}
    # Smooth weighted round-robin (nginx algorithm): weights =
    # allocation; deterministic, prefixes stay category-balanced.
    total = sum(w for _, w in ALLOC)
    cur = {c: 0 for c, _ in ALLOC}
    idx = {c: 0 for c, _ in ALLOC}
    out = []
    for _ in range(total):
        best = None
        for cat, w in ALLOC:
            if idx[cat] >= len(picked[cat]):
                continue
            cur[cat] += w
            if best is None or cur[cat] > cur[best]:
                best = cat
        cur[best] -= total
        out.append(picked[best][idx[best]])
        idx[best] += 1
    return out, stats


def http_json(server, path, body, timeout=120):
    req = urllib.request.Request(
        server + path, json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ggml_tokenizer(server):
    def tokenize(user_msg):
        tpl = http_json(server, "/apply-template", {
            "messages": [{"role": "user", "content": user_msg}],
            "chat_template_kwargs": {"enable_thinking": False}})
        rendered = tpl["prompt"] + "Answer:"
        tok = http_json(server, "/tokenize", {"content": rendered})
        ids = tok["tokens"]
        if ids and isinstance(ids[0], dict):
            ids = [t["id"] for t in ids]
        if ids[-len(SUFFIX_IDS):] != SUFFIX_IDS:
            raise RuntimeError(
                f"prompt tail {ids[-4:]} != suffix {SUFFIX_IDS} "
                f"(rendered tail {rendered[-40:]!r})")
        return ids
    return tokenize


def assert_letter_ids(server):
    for i, lid in enumerate(LETTER_IDS):
        det = http_json(server, "/detokenize", {"tokens": [lid]})
        want = " " + chr(65 + i)
        if det.get("content") != want:
            raise RuntimeError(
                f"letter id {lid} detokenizes "
                f"{det.get('content')!r} != {want!r}")


def read_parquet(path):
    size = os.path.getsize(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    if size != DATASET["bytes"] or h.hexdigest() != DATASET["sha256"]:
        raise RuntimeError(
            f"parquet pin mismatch: {size} B sha256 {h.hexdigest()} "
            f"!= {DATASET['bytes']} B {DATASET['sha256']}")
    import pyarrow.parquet as pq  # pod installs pyarrow (step)
    table = pq.read_table(path)
    return table.to_pylist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    rows = read_parquet(a.parquet)
    assert_letter_ids(a.server)
    frozen, stats = select(rows, ggml_tokenizer(a.server))
    with open(a.out, "w") as f:
        for r in frozen:
            f.write(json.dumps(r) + "\n")
        f.flush()
        os.fsync(f.fileno())
    meta = {"dataset": DATASET, "n_rows": len(rows),
            "n_frozen": len(frozen), "alloc": dict(ALLOC),
            "stats": stats, "letter_ids": LETTER_IDS,
            "suffix_ids": SUFFIX_IDS,
            "prompts_sha256": hashlib.sha256(
                open(a.out, "rb").read()).hexdigest(),
            "qids": [r["qid"] for r in frozen]}
    with open(a.meta, "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({"n_frozen": len(frozen),
                      "prompts_sha256": meta["prompts_sha256"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
