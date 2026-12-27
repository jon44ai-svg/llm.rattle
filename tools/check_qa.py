#!/usr/bin/env python3
"""s235 QA CI subset: fast deterministic gate over bench-qa (s205),
runnable in the python CI job -- no model, no compiler, seconds.

The real 30-prompt run needs the model + engine binary (~8-10 min
contended [VM t1]) and stays a local run (bench-qa/run_qa.py). This
subset gates everything around it that can rot silently:

1. questions.json schema: 30 prompts, unique ids/prompts, category
   counts, non-empty expect_any/expect_regex, regexes compile.
2. Scorer semantics (run_qa.check imported, not copied): substring
   case-insensitive, regex case-sensitive (Au passes, au/audience
   do not), miss fails.
3. Committed v17 baseline integrity: results-v17.txt ids/order match
   questions.json, every recorded answer re-scores to its recorded
   PASS/FAIL under the current scorer, RESULT/category lines match
   a recount, known fails are exactly cap-australia + js-vs-ts.
4. Harness plumbing end-to-end on a deterministic subset (one prompt
   per category) with a stub engine in a temp copy: exit 0, all
   PASS, gen_sha identical across two runs; a wrong-answer stub
   records FAIL but still exits 0 (pass rate is data, not a gate).

Usage: python3 tools/check_qa.py   (exit 0 iff all pass)
"""
import ast
import collections
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QA = os.path.join(ROOT, "bench-qa")
EXPECTED_CATS = {"geography": 6, "science": 10, "math": 7,
                 "history-lit": 5, "code": 2}
KNOWN_FAILS = {"cap-australia", "js-vs-ts"}
# Deterministic subset: first prompt of each category, file order.
SUBSET_ANSWERS = {
    "cap-france": "The capital of France is Paris.",
    "largest-planet": "Jupiter is the largest planet.",
    "add-17-25": "17 + 25 = 42.",
    "hamlet-author": "William Shakespeare wrote Hamlet.",
    "python-append": "Use append() to add to the end.",
}


def load_run_qa():
    spec = importlib.util.spec_from_file_location(
        "run_qa", os.path.join(QA, "run_qa.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_questions(qs):
    failures = []
    if len(qs) != 30:
        failures.append(f"questions: {len(qs)} != 30")
    ids = [q.get("id") for q in qs]
    if len(set(ids)) != len(ids):
        failures.append("questions: duplicate ids")
    prompts = [q.get("prompt") for q in qs]
    if len(set(prompts)) != len(prompts) or not all(prompts):
        failures.append("questions: duplicate/empty prompts")
    cats = dict(collections.Counter(q.get("category") for q in qs))
    if cats != EXPECTED_CATS:
        failures.append(f"questions: categories {cats} != {EXPECTED_CATS}")
    for q in qs:
        expect = q.get("expect_any", []) + q.get("expect_regex", [])
        if not expect or not all(isinstance(e, str) and e for e in expect):
            failures.append(f"questions: {q.get('id')} empty expect")
        for r in q.get("expect_regex", []):
            try:
                re.compile(r)
            except re.error as e:
                failures.append(f"questions: {q['id']} bad regex {r!r}: {e}")
    return failures


def check_scorer(run_qa, by_id):
    cases = [
        # (question id, answer, expected) -- substring is ci,
        # regex is case-sensitive with word boundaries.
        ("cap-france", "paris is the capital", True),
        ("cap-france", "The capital is London.", False),
        ("symbol-gold", "The symbol is Au.", True),
        ("symbol-gold", "The symbol is au.", False),
        ("symbol-gold", "An audience favourite.", False),
        ("sqrt-144", "It is 12.", True),
        ("sqrt-144", "It is 120.", False),
        ("currency-japan", "It is the ¥.", True),
    ]
    return [f"scorer: {qid} {ans!r} -> {run_qa.check(by_id[qid], ans)}"
            f" != {want}"
            for qid, ans, want in cases
            if run_qa.check(by_id[qid], ans) != want]


def check_baseline(run_qa, qs, by_id):
    failures = []
    lines = open(os.path.join(QA, "results-v17.txt")).read().splitlines()
    seen, cats, fails = [], {}, set()
    for i, ln in enumerate(lines):
        m = re.match(r"(PASS|FAIL) \[([^\]]+)\] (\S+) expect=.* "
                     r"gen_sha=([0-9a-f]{12}) gen_len=(\d+)$", ln)
        if not m:
            if ln.startswith(("PASS ", "FAIL ")):
                failures.append(f"baseline: unparseable line {ln!r:.100}")
            continue
        verdict, cat, qid = m.group(1), m.group(2), m.group(3)
        seen.append(qid)
        if qid not in by_id or by_id[qid]["category"] != cat:
            failures.append(f"baseline: {qid} unknown/category mismatch")
            continue
        if lines[i + 1] != f"  Q: {by_id[qid]['prompt']}":
            failures.append(f"baseline: {qid} prompt drift")
        answer = ast.literal_eval(lines[i + 2].strip()[len("A: "):])
        if run_qa.check(by_id[qid], answer) != (verdict == "PASS"):
            failures.append(f"baseline: {qid} re-score != {verdict}")
        c = cats.setdefault(cat, [0, 0])
        c[0] += verdict == "PASS"
        c[1] += 1
        if verdict == "FAIL":
            fails.add(qid)
    if seen != [q["id"] for q in qs]:
        failures.append("baseline: ids/order != questions.json")
    if fails != KNOWN_FAILS:
        failures.append(f"baseline: fails {sorted(fails)} != known")
    passed = sum(c[0] for c in cats.values())
    want = [f"RESULT v17: {passed}/{len(qs)} = {passed / len(qs):.1%}"]
    want += [f"  {cat}: {cats[cat][0]}/{cats[cat][1]}"
             for cat in sorted(cats)]
    if lines[-len(want):] != want:
        failures.append(f"baseline: summary {lines[-len(want):]} != {want}")
    return failures


STUB = """#!/usr/bin/env python3
import sys
answers = %r
prompt = sys.argv[sys.argv.index("--prompt") + 1]
text = answers.get(prompt, "I do not know.")
for i, tok in enumerate(text.split()):
    print(f"gen {i} {1000 + i}")
print("text_begin")
print(text)
print("text_end")
"""


def run_stub_subset(qs, by_id, answers_by_id):
    """Copy harness+questions to a temp dir, run stub engine on the
    deterministic subset; return (rc, results text). Repo untouched."""
    subset = [q for q in qs if q["id"] in SUBSET_ANSWERS]
    assert [q["category"] for q in subset] == sorted(
        EXPECTED_CATS, key=lambda c: [q["category"] for q in qs].index(c))
    answers = {by_id[qid]["prompt"]: text
               for qid, text in answers_by_id.items()}
    with tempfile.TemporaryDirectory(prefix="check-qa-") as td:
        shutil.copy(os.path.join(QA, "run_qa.py"), td)
        shutil.copy(os.path.join(QA, "questions.json"), td)
        stub = os.path.join(td, "stub_engine.py")
        open(stub, "w").write(STUB % answers)
        os.chmod(stub, 0o755)
        model = os.path.join(td, "dummy.gguf")
        open(model, "wb").write(b"stub")
        out = subprocess.run(
            [sys.executable, os.path.join(td, "run_qa.py"),
             "--engine", f"stub={stub}", "--model", model,
             "--cpu", "0",
             "--only", ",".join(q["id"] for q in subset)],
            capture_output=True, text=True, timeout=120)
        results = ""
        path = os.path.join(td, "results-stub.txt")
        if os.path.exists(path):
            results = open(path).read()
        return out.returncode, out.stdout + out.stderr, results


def check_harness(qs, by_id):
    failures = []
    rc, log, results = run_stub_subset(qs, by_id, SUBSET_ANSWERS)
    n = len(SUBSET_ANSWERS)
    if rc != 0 or f"RESULT stub: {n}/{n} = 100.0%" not in results:
        failures.append(f"harness: stub subset rc={rc} log={log[-500:]}")
    shas = re.findall(r"gen_sha=([0-9a-f]{12})", results)
    rc2, _, results2 = run_stub_subset(qs, by_id, SUBSET_ANSWERS)
    if rc2 != 0 or re.findall(r"gen_sha=([0-9a-f]{12})", results2) != shas:
        failures.append("harness: gen_sha not deterministic across runs")
    wrong = dict(SUBSET_ANSWERS, **{"cap-france": "London."})
    rc3, _, results3 = run_stub_subset(qs, by_id, wrong)
    if rc3 != 0 or f"RESULT stub: {n - 1}/{n}" not in results3 \
            or "FAIL [geography] cap-france" not in results3:
        failures.append("harness: wrong answer must FAIL but exit 0")
    return failures


def main():
    t0 = time.time()
    qs = json.load(open(os.path.join(QA, "questions.json")))["questions"]
    by_id = {q["id"]: q for q in qs}
    run_qa = load_run_qa()
    failures = (check_questions(qs) + check_scorer(run_qa, by_id)
                + check_baseline(run_qa, qs, by_id)
                + check_harness(qs, by_id))
    for f in failures:
        print(f"FAIL {f}")
    print(f"qa CI subset: {'PASS' if not failures else 'FAIL'} "
          f"(30 questions, baseline 28/30 re-scored, "
          f"{len(SUBSET_ANSWERS)}-prompt stub subset x3, "
          f"{time.time() - t0:.1f}s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
