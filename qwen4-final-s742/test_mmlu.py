#!/usr/bin/env python3
"""Synthetic unit tests for mmlu_subset + mmlu_metrics (s742).
No network, no dataset: fake rows + fake tokenizer."""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mmlu_metrics as M  # noqa: E402
import mmlu_subset as S  # noqa: E402


def fake_rows(per_cat=30):
    rows = []
    for cat, _ in S.ALLOC:
        for i in range(per_cat):
            rows.append({
                "question_id": f"{cat}-{i}",
                "question": f"Question {i} about {cat}?",
                "options": [f"opt{j}" for j in range(10)],
                "answer_index": i % 10,
                "category": cat,
            })
    return rows


def fake_tok(msg):
    # 1 token per 4 chars + suffix; long questions exceed 512.
    return [1] * (len(msg) // 4) + S.SUFFIX_IDS


def test_alloc_and_nesting():
    frozen, stats = S.select(fake_rows(), fake_tok)
    assert len(frozen) == 100
    from collections import Counter
    assert Counter(r["category"] for r in frozen) == dict(S.ALLOC)
    # Deterministic + nested prefixes are prefixes.
    frozen2, _ = S.select(fake_rows(), fake_tok)
    assert [r["qid"] for r in frozen] == [r["qid"] for r in frozen2]
    assert frozen[:50] == frozen[:75][:50]
    # Hash order within category preserved in interleave.
    for cat, want in S.ALLOC:
        got = [r["qid"] for r in frozen if r["category"] == cat]
        cands = sorted(
            (r for r in fake_rows() if r["category"] == cat),
            key=S.sort_key)
        assert got == [S.qid_of(r) for r in cands[:want]], cat
    # Interleave is balanced: first 14 cover many categories.
    assert len({r["category"] for r in frozen[:14]}) >= 10
    print("PASS alloc=100, hash order, nested prefixes, interleave")


def test_eligibility_replace_next():
    rows = fake_rows()
    # Poison the first hash-ordered math candidate each way.
    math_rows = sorted((r for r in rows if r["category"] == "math"),
                       key=S.sort_key)
    math_rows[0]["options"] = math_rows[0]["options"][:9]
    math_rows[1]["answer_index"] = 10
    math_rows[2]["question"] = "  "
    math_rows[3]["options"][0] = ""
    math_rows[4]["question"] = "x" * 2000          # chars > 1500
    math_rows[5]["question"] = "word " * 290       # chars ok? no:
    # 1450 chars + options > 1500 -> static reject; make token-long
    # but char-short instead via tokenizer below.
    math_rows[5]["question"] = "y" * 1400
    frozen, stats = S.select(rows, fake_tok)
    qids = {r["qid"] for r in frozen}
    for r in math_rows[:5]:
        assert S.qid_of(r) not in qids, r["question_id"]
    # math_rows[5]: 1400 chars + 40 option chars <= 1500, eligible.
    assert S.qid_of(math_rows[5]) in qids
    assert len(frozen) == 100  # replaced by next candidates
    # Tokenized >512 replace-next: tokenizer explodes on 'y'*1400.
    def tok2(msg):
        if "yyyy" in msg:
            return [1] * 600
        return fake_tok(msg)
    rows2 = fake_rows()
    m2 = sorted((r for r in rows2 if r["category"] == "math"),
                key=S.sort_key)
    m2[0]["question"] = "y" * 1400  # chars 1400+opts<=1500? opts 40
    frozen2, stats2 = S.select(rows2, tok2)
    assert S.qid_of(m2[0]) not in {r["qid"] for r in frozen2}
    assert stats2["math"]["too_long"] == 1
    print("PASS eligibility (options/answer/empty/chars) + "
          "tokenized>512 replace-next")


def test_prompt_exact():
    row = {"question": "2+2?", "category": "math",
           "options": [str(i) for i in range(10)],
           "answer_index": 4, "question_id": "x"}
    want = ("Answer the following multiple-choice question about "
            "math. Respond with only the letter of the correct "
            "answer.\n\nQuestion: 2+2?\nOptions:\n"
            "A. 0\nB. 1\nC. 2\nD. 3\nE. 4\nF. 5\nG. 6\nH. 7\n"
            "I. 8\nJ. 9")
    assert S.user_message(row) == want
    assert sum(w for _, w in S.ALLOC) == 100
    assert S.LETTER_IDS == [357, 417, 351, 414, 458, 426, 469,
                            462, 353, 604]
    assert S.SUFFIX_IDS == [15666, 25]
    print("PASS prompt exact, alloc sums 100, letter/suffix ids")


def test_metrics():
    prompts = [{"qid": f"q{i}", "category": "math" if i < 5
                else "law", "answer_index": i % 10}
               for i in range(10)]
    def scores(picks):
        return [{"qid": f"q{i}",
                 "letter_logits": [10.0 if j == picks[i] else 0.0
                                   for j in range(10)]}
                for i in range(10)]
    # cand: all correct except q0; ggml: all correct except q1,q2.
    cand = scores([1] + [i % 10 for i in range(1, 10)])
    ggml = scores([0, 0, 0] + [i % 10 for i in range(3, 10)])
    m = M.metrics(prompts, cand, ggml)
    assert m["n_paired"] == 10
    assert m["cand_correct"] == 9 and m["ggml_correct"] == 8
    assert abs(m["paired_diff_cand_minus_ggml"] - 0.1) < 1e-12
    assert m["discordant_b_cand_right_ggml_wrong"] == 2
    assert m["discordant_c_cand_wrong_ggml_right"] == 1
    # McNemar b=2,c=1: 2*(C3,0+C3,1)/8 = 1.0
    assert m["mcnemar_exact_p"] == 1.0
    assert M.mcnemar_exact(9, 1) == 2 * (1 + 10) / 1024
    assert M.mcnemar_exact(0, 0) == 1.0
    lo, hi = M.wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    assert m["letter_agreement"] == 0.7
    assert 0 < m["cohen_kappa"] < 1
    assert m["letter_kl_cand_ggml_mean"] > 0
    # Identical scores -> KL 0, kappa 1.
    m2 = M.metrics(prompts, cand, cand)
    assert m2["letter_kl_cand_ggml_mean"] == 0
    assert m2["cohen_kappa"] == 1.0 and m2["letter_agreement"] == 1
    assert m["per_category_counts"]["math"]["n"] == 5
    assert "Not comparable" in m["non_comparability"]
    # Unpaired qids excluded.
    m3 = M.metrics(prompts, cand[:4], ggml)
    assert m3["n_paired"] == 4
    print("PASS metrics: diff/b/c/McNemar/Wilson/kappa/KL/"
          "per-category/non-comparability")


def test_pod_final_pure():
    import pod_final as F
    assert F.choose_n(5, 30, 1000) == 100
    assert F.choose_n(10, 30, 800) == 75
    assert F.choose_n(10, 30, 600) == 50
    assert F.choose_n(100, 30, 600) == 50  # floor, hard stop guards
    units = [{"threads": 8, "cand_pp": 40 + i, "cand_tg32": 10,
              "ggml_pp": 50, "ggml_tg32": 12} for i in range(5)]
    units += [{"threads": 1, "cand_pp": 10, "cand_tg32": 2,
               "ggml_pp": 12.66, "ggml_tg32": 2.43}]
    s = F.bench_summary(units)
    assert s["8"]["rounds"] == 5 and s["1"]["rounds"] == 1
    assert abs(s["8"]["pp_ratio_cand_ggml"] - 42 / 50) < 1e-9
    assert abs(s["8"]["tg32_ratio_cand_ggml"] - 10 / 12) < 1e-9
    assert s["8"]["cand_pp_aa_iqr_over_median"] is not None
    assert s["1"]["cand_pp_aa_iqr_over_median"] is None
    print("PASS pod_final choose_n adaptive + bench_summary ratios")


def main():
    test_alloc_and_nesting()
    test_pod_final_pure()
    test_eligibility_replace_next()
    test_prompt_exact()
    test_metrics()
    print("test_mmlu ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
