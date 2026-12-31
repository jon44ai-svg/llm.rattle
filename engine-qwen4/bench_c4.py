#!/usr/bin/env python3
"""C4 (s742) gate: attn-proj/HC prefill batching, head-final-only,
glue fusion, shelf cache + final-pod tooling (--score-batch,
--bench). Synthetic only, no ggml claim; host + threads labelled.

Checks: C4 stdout == C3 binary stdout bitwise (decode+prefill,
hidden=512 fixture from bench_c3; C3 binary at /tmp/engine_c3 if
present); score-batch final-position letter logits/top20/
logsumexp == gen path at last prompt position; identical
question twice (and after a different question) identical except
wall_s/shelf counters (state reset); --resume skips done qids;
--bench rounds exact, tg argmax chain == gen path, --bench-stdin
triggering. Timing: median-of-5 interleaved C4 vs C3 prefill/
decode (not-slower-than-5% gate; real gain is DRAM, pod-gated).
"""
import json
import math
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_qwen4")
C3 = "/tmp/engine_c3"
sys.path.insert(0, HERE)
import bench_c3  # noqa: E402
import gen_fixture  # noqa: E402

FIX = bench_c3.FIX
PROMPT37 = bench_c3.PROMPT37
LETTERS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]


def run(engine, args, inp=None):
    r = subprocess.run([engine, *args], capture_output=True,
                       text=True, input=inp)
    assert r.returncode == 0, (args, r.stderr[-800:])
    return r.stdout


def gen_logits(prompt_csv):
    """Full logits at last prompt position via gen path."""
    out = run(ENGINE, [FIX, prompt_csv, "1"])
    ids = [int(x) for x in prompt_csv.split(",")]
    vals = {}
    for line in out.splitlines():
        p = line.split()
        if p and p[0] == "vals" and int(p[2]) == len(ids) - 1:
            vals[int(p[3])] = float(p[4])
    assert vals, "no vals at last prompt pos"
    return [vals[i] for i in sorted(vals)]


def score_gate(tmp):
    q1 = [int(x) for x in PROMPT37.split(",")]
    q2 = [(i * 13 + 7) % 3000 for i in range(21)]
    rows = [
        {"qid": "q1", "ids": q1, "letter_ids": LETTERS},
        {"qid": "q2", "ids": q2, "letter_ids": LETTERS},
        {"qid": "q1-again", "ids": q1, "letter_ids": LETTERS},
    ]
    prompts = os.path.join(tmp, "prompts.jsonl")
    scores = os.path.join(tmp, "scores.jsonl")
    with open(prompts, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    out = run(ENGINE, [FIX, "--score-batch", prompts, "--out",
                       scores, "--threads", "4", "--heartbeat"])
    start = json.loads(out.splitlines()[0])
    assert start["mode"] == "score-batch-start"
    assert start["n_questions"] == 3 and start["already_done"] == 0
    got = [json.loads(x) for x in open(scores)]
    assert [g["qid"] for g in got] == ["q1", "q2", "q1-again"]
    # Final-position logits == gen path (exact float text roundtrip
    # at 1e-10 formatting; compare within 1e-9).
    ref = gen_logits(PROMPT37)
    g = got[0]
    assert g["n_prompt"] == 37
    for li, lid in enumerate(LETTERS):
        assert abs(g["letter_logits"][li] - ref[lid]) < 1e-9, \
            (li, g["letter_logits"][li], ref[lid])
    assert g["argmax_id"] == max(range(len(ref)),
                                 key=lambda i: (ref[i], -i))
    assert abs(g["top1_logit"] - ref[g["argmax_id"]]) < 1e-9
    lse = math.log(sum(math.exp(x) for x in ref))
    assert abs(g["logsumexp"] - lse) < 1e-6, (g["logsumexp"], lse)
    top20 = sorted(range(len(ref)),
                   key=lambda i: (-ref[i], i))[:20]
    assert [t[0] for t in g["top20"]] == top20
    for (tid, tv), rid in zip(g["top20"], top20):
        assert abs(tv - ref[rid]) < 1e-9
    assert g["shelf"]["cap_bytes"] > 0 and "hits" in g["shelf"]
    # State reset: q1 again after q2 identical except wall/shelf.
    a, b = dict(got[0]), dict(got[2])
    for k in ("qid", "wall_s", "shelf"):
        a.pop(k); b.pop(k)
    assert a == b, "identical question after another differs"
    print("PASS score-batch == gen path final position; "
          "state reset identical; shelf stats present")
    # Resume: rerun skips all, file unchanged.
    before = open(scores).read()
    out = run(ENGINE, [FIX, "--score-batch", prompts, "--out",
                       scores, "--resume"])
    done = json.loads(out.splitlines()[-1])
    assert done["scored"] == 0 and done["skipped"] == 3, done
    assert open(scores).read() == before
    # Resume after partial: truncate to first line, rerun appends 2.
    with open(scores, "w") as f:
        f.write(before.splitlines()[0] + "\n")
    out = run(ENGINE, [FIX, "--score-batch", prompts, "--out",
                       scores, "--resume"])
    done = json.loads(out.splitlines()[-1])
    assert done["scored"] == 2 and done["skipped"] == 1, done
    got2 = [json.loads(x) for x in open(scores)]
    assert [x["qid"] for x in got2] == ["q1", "q2", "q1-again"]
    print("PASS score-batch --resume skips done qids "
          "(full + partial)")


def bench_gate():
    out = run(ENGINE, [FIX, PROMPT37, "--bench",
                       "--bench-rounds", "2",
                       "--bench-threads", "4,1"])
    lines = [json.loads(x) for x in out.splitlines()
             if x.startswith("{")]
    assert lines[0]["mode"] == "bench-start"
    assert lines[0]["prompt_cycled"] is True
    rounds = [x for x in lines if x["mode"] == "bench-round"]
    assert [(r["round"], r["threads"]) for r in rounds] == \
        [(1, 4), (1, 1), (2, 4), (2, 1)], rounds
    assert rounds[0]["tg128_wall_s"] is not None
    assert rounds[2]["tg128_wall_s"] is None
    for r in rounds:
        assert r["pp128_tok_s"] > 0 and r["tg32_tok_s"] > 0
    # tg chain == gen path: pp128 cycled prompt, greedy continuation.
    pp = [int(x) for x in PROMPT37.split(",")]
    pp128 = [pp[i % len(pp)] for i in range(128)]
    ref_out = run(ENGINE, [FIX, ",".join(map(str, pp128)), "9",
                           "--prefill"])
    gen = [int(x.split()[2]) for x in ref_out.splitlines()
           if x.startswith("gen ")]
    # bench gen_head = argmax after each decode step; gen[0] is
    # argmax after prompt, gen[1:] after feeding gen[:-1].
    assert rounds[0]["gen_ids_head"] == gen[1:9], \
        (rounds[0]["gen_ids_head"], gen)
    print(f"PASS --bench rounds/threads exact, tg128 anchor r1 "
          f"only, tg chain == gen path; pp128 t4="
          f"{rounds[0]['pp128_tok_s']} tok/s tg32 t4="
          f"{rounds[0]['tg32_tok_s']} tok/s [synthetic]")
    # stdin triggering: 1 round x 1 thread needs 1 trigger line.
    out = run(ENGINE, [FIX, PROMPT37, "--bench",
                       "--bench-rounds", "1",
                       "--bench-threads", "2", "--bench-stdin"],
              inp="go\n")
    modes = [json.loads(x)["mode"] for x in out.splitlines()
             if x.startswith("{")]
    assert modes == ["bench-start", "bench-ready", "bench-round",
                     "bench-done"], modes
    print("PASS --bench-stdin ready/trigger protocol")


def timing_gate():
    if not os.path.exists(C3):
        print(f"SKIP C3 comparison: {C3} absent")
        return
    dec = run(ENGINE, [FIX, PROMPT37, "8"])
    assert run(C3, [FIX, PROMPT37, "8"]) == dec
    assert run(C3, [FIX, PROMPT37, "8", "--prefill"]) == \
        run(ENGINE, [FIX, PROMPT37, "8", "--prefill"])
    print("PASS C4 stdout == C3 stdout bitwise (decode+prefill)")
    for label, prompt, gen, extra in (
            ("decode prompt4 gen24 t1", "2,10,20,30", 24, []),
            ("prefill prompt37 gen2 t1", PROMPT37, 2, ["--prefill"]),
            ("prefill prompt37 gen2 t4", PROMPT37, 2,
             ["--prefill", "--threads", "4"])):
        c4, c3 = [], []
        for rnd in range(5):
            order = [(ENGINE, c4), (C3, c3)] if rnd % 2 == 0 \
                else [(C3, c3), (ENGINE, c4)]
            for eng, acc in order:
                t0 = time.perf_counter()
                run(eng, [FIX, prompt, str(gen), *extra])
                acc.append(time.perf_counter() - t0)
        m4, m3 = statistics.median(c4), statistics.median(c3)
        print(f"[VM synthetic {label}] C4 median={m4:.3f}s "
              f"C3 median={m3:.3f}s ratio C3/C4={m3 / m4:.3f}x")
        assert m4 <= m3 * 1.05, f"{label}: C4 >5% slower than C3"


def main():
    bench_c3.build_fixture()
    host = "unknown"
    with open("/proc/cpuinfo") as f:
        for ln in f:
            if ln.startswith("model name"):
                host = ln.split(":", 1)[1].strip()
                break
    print(f"host={host} loadavg={os.getloadavg()}")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        score_gate(tmp)
    bench_gate()
    timing_gate()
    print("bench_c4 ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
