#!/usr/bin/env python3
"""s205 QA suite harness [VM t1].

30 static prompts (questions.json), greedy substring/regex gate,
reusable for any candidate binary:

  python3 run_qa.py                          # v17 default
  python3 run_qa.py --engine v19=../engine-v19-topk/engine_v19topk
  python3 run_qa.py --engine v17=BIN --engine cand=BIN2  # + agreement

Each engine runs every prompt sequentially, taskset -c $CPU(3),
--prompt Q --gen $GEN(48) --temp 0 (greedy; --temp/--seed/--top-k
overridable). Answer = text_begin..text_end block. Pass = any
expect_any substring (case-insensitive) or expect_regex hit.
With >1 engine, gen-id agreement vs the first engine is reported
(bit-identical candidates must agree 100%; numerics-changing ones
like kvf16 are judged on pass-rate parity + agreement).

Writes results-<label>.txt per engine (full answers + gen_sha)
and prints pass rate overall + per category. Exit 0 always on a
completed run (pass rate is data, not a gate); exit 2 on harness
error (missing binary/model, engine crash, unparseable output).
Timings are not a bench: sibling contention applies, loadavg is
recorded in each results file.
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
DEFAULT_ENGINE = ("v17", os.path.expanduser(
    "~/workspace/llm.rattle-build/engine_v17"))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--engine", action="append", default=[],
                   metavar="LABEL=PATH",
                   help="repeatable; default v17 prebuilt binary")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--gen", type=int, default=48)
    p.add_argument("--temp", default="0")
    p.add_argument("--seed", default="42")
    p.add_argument("--top-k", default="40")
    p.add_argument("--cpu", default=os.environ.get("CPU", "3"))
    p.add_argument("--extra", default="",
                   help="extra engine args, shlex-split (e.g. '--kv auto')")
    p.add_argument("--only", default="",
                   help="comma-separated question ids (subset run)")
    a = p.parse_args()
    engines = []
    for spec in a.engine or [f"{DEFAULT_ENGINE[0]}={DEFAULT_ENGINE[1]}"]:
        label, _, path = spec.partition("=")
        if not path:
            p.error(f"--engine needs LABEL=PATH, got {spec!r}")
        engines.append((label, os.path.expanduser(path)))
    a.engines = engines
    return a


def run_one(binary, model, prompt, a):
    cmd = ["taskset", "-c", a.cpu, binary, model,
           "--prompt", prompt, "--gen", str(a.gen),
           "--temp", a.temp, "--seed", a.seed, "--top-k", a.top_k]
    cmd += shlex.split(a.extra)
    out = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=1800)
    log = out.stdout + out.stderr
    if out.returncode != 0:
        raise RuntimeError(f"engine rc={out.returncode}: {log[-1500:]}")
    gen, text, inside = [], [], False
    for ln in log.splitlines():
        if ln.startswith("gen "):
            gen.append(int(ln.split()[2]))
        if ln == "text_begin":
            inside = True
        elif ln == "text_end":
            inside = False
        elif inside:
            text.append(ln)
    if not gen or not text:
        raise RuntimeError(f"unparseable engine output: {log[-1500:]}")
    return gen, "\n".join(text).strip()


def check(q, answer):
    low = answer.lower()
    if any(e.lower() in low for e in q.get("expect_any", [])):
        return True
    return any(re.search(r, answer) for r in q.get("expect_regex", []))


def main():
    a = parse_args()
    for label, path in a.engines:
        if not os.access(path, os.X_OK):
            print(f"missing/non-executable engine {label}: {path}",
                  file=sys.stderr)
            return 2
    if not os.path.exists(a.model):
        print(f"missing model: {a.model}", file=sys.stderr)
        return 2
    qs = json.load(open(os.path.join(HERE, "questions.json")))["questions"]
    if a.only:
        keep = set(a.only.split(","))
        qs = [q for q in qs if q["id"] in keep]
        assert qs, f"--only matched nothing: {a.only}"
    all_gen = {}
    for label, binary in a.engines:
        lines = [f"bench-qa label={label} binary={binary} "
                 f"model={a.model} gen={a.gen} temp={a.temp} "
                 f"seed={a.seed} top_k={a.top_k} cpu={a.cpu} "
                 f"extra={a.extra!r} [VM t1]",
                 f"loadavg_start={os.getloadavg()} "
                 f"date={time.strftime('%Y-%m-%dT%H:%M:%S%z')}"]
        cats, passed = {}, 0
        all_gen[label] = {}
        for q in qs:
            gen, answer = run_one(binary, a.model, q["prompt"], a)
            ok = check(q, answer)
            passed += ok
            c = cats.setdefault(q["category"], [0, 0])
            c[0] += ok
            c[1] += 1
            all_gen[label][q["id"]] = gen
            gh = hashlib.sha256(
                ",".join(map(str, gen)).encode()).hexdigest()[:12]
            expect = q.get("expect_any", []) + q.get("expect_regex", [])
            lines.append(
                f"{'PASS' if ok else 'FAIL'} [{q['category']}] "
                f"{q['id']} expect={expect} gen_sha={gh} "
                f"gen_len={len(gen)}\n  Q: {q['prompt']}\n"
                f"  A: {answer[:400]!r}")
            print(f"[{label}] {'PASS' if ok else 'FAIL'} {q['id']}",
                  flush=True)
        lines.append(f"loadavg_end={os.getloadavg()}")
        lines.append(f"RESULT {label}: {passed}/{len(qs)} "
                     f"= {passed / len(qs):.1%}")
        for cat in sorted(cats):
            p_, n_ = cats[cat]
            lines.append(f"  {cat}: {p_}/{n_}")
        out_path = os.path.join(HERE, f"results-{label}.txt")
        open(out_path, "w").write("\n".join(lines) + "\n")
        print("\n".join(lines[-1 - len(cats):]))
        print(f"wrote {out_path}")
    if len(a.engines) > 1:
        base = a.engines[0][0]
        for label, _ in a.engines[1:]:
            agree = total = exact = 0
            for q in qs:
                g0, g1 = all_gen[base][q["id"]], all_gen[label][q["id"]]
                agree += sum(x == y for x, y in zip(g0, g1))
                total += min(len(g0), len(g1))
                exact += g0 == g1
            print(f"AGREE {label} vs {base}: gen ids {agree}/{total} "
                  f"= {agree / total:.1%}, exact answers "
                  f"{exact}/{len(qs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
