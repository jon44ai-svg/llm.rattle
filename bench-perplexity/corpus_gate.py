#!/usr/bin/env python3
"""s204 larger perplexity corpus gate [VM t1].

Extends s83/s188 (Gettysburg only, 315 scored tokens) to a
fixed multi-text public-domain corpus: Gettysburg (../text.txt)
+ corpus/*.txt (Declaration, Constitution, Hamlet soliloquy,
Pride and Prejudice, Tale of Two Cities, Alice, Moby-Dick
openings; transcriptions as committed, sha256 in README).

Baseline = ../engine-v18-ppl/engine_v18ppl (v17 + --score).
Candidate = ../archive/perf-kvf16-gate/engine_kvf16ppl (kvf16 +
--score). Each text scored separately, raw, teacher-forced;
aggregate is token-weighted over all texts. Per-token dNLL
stats pooled. Sequential taskset -c 3 [VM t1]; quality
numbers deterministic, timings not quoted.
Writes corpus_result.txt (summary) + corpus_logs/ per run.
"""
import hashlib
import math
import os
import re
import statistics
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser(
    "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ENGINES = {
    "v17": os.path.join(HERE, "..", "archive/engine-v18-ppl",
                        "engine_v18ppl"),
    "kvf16": os.path.join(HERE, "..", "archive", "perf-kvf16-gate",
                          "engine_kvf16ppl"),
}
TEXTS = [("gettysburg", os.path.join(HERE, "text.txt"))] + [
    (os.path.splitext(f)[0], os.path.join(HERE, "corpus", f))
    for f in sorted(os.listdir(os.path.join(HERE, "corpus")))
    if f.endswith(".txt")]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run(binary, text):
    cmd = ["taskset", "-c", "3", binary, MODEL,
           "--raw", "--prompt", text, "--score"]
    out = subprocess.run(cmd, capture_output=True, text=True,
                         timeout=1800)
    assert out.returncode == 0, (cmd[:5], out.returncode,
                                 out.stdout[-1000:],
                                 out.stderr[-1000:])
    return out.stdout + out.stderr


def parse(log):
    rows = {}
    for ln in log.splitlines():
        m = re.match(r"score pos=(\d+) tok=(\d+) target=(\d+) "
                     r"nll=(-?[\d.]+) top1=(\d+)", ln)
        if m:
            rows[int(m.group(1))] = (int(m.group(3)),
                                     float(m.group(4)),
                                     int(m.group(5)))
    m = re.search(r"ppl tokens_scored=(\d+) mean_nll=([\d.]+) "
                  r"ppl=([\d.]+) top1=(\d+)/(\d+)", log)
    assert m, log[-1000:]
    return rows, int(m.group(1)), float(m.group(2)), \
        int(m.group(4))


def main():
    os.makedirs(os.path.join(HERE, "corpus_logs"),
                exist_ok=True)
    lines = [f"model sha256 {sha(MODEL)}"]
    agg = {k: [0, 0.0, 0] for k in ENGINES}  # n, nll sum, top1
    dnll, agree, total = [], 0, 0
    for name, path in TEXTS:
        text = open(path).read().rstrip("\n")
        lines.append(f"text {name} sha256 {sha(path)}")
        per = {}
        for label, binary in ENGINES.items():
            log = run(binary, text)
            open(os.path.join(
                HERE, "corpus_logs",
                f"{name}_{label}.txt"), "w").write(log)
            rows, n, mean, top1 = parse(log)
            per[label] = (rows, n, mean, top1)
            agg[label][0] += n
            agg[label][1] += mean * n
            agg[label][2] += top1
            print(name, label, n, f"{mean:.6f}",
                  f"ppl={math.exp(mean):.4f}", flush=True)
        (r17, n, m17, t17), (r16, n2, m16, t16) = \
            per["v17"], per["kvf16"]
        assert n == n2 and set(r17) == set(r16)
        assert all(r17[p][0] == r16[p][0] for p in r17)
        d = [r16[p][1] - r17[p][1] for p in sorted(r17)]
        dnll += d
        agree += sum(r17[p][2] == r16[p][2] for p in r17)
        total += n
        lines.append(
            f"{name:22s} n={n} v17 mean_nll={m17:.6f} "
            f"ppl={math.exp(m17):.4f} top1={t17}/{n} | "
            f"kvf16 mean_nll={m16:.6f} "
            f"ppl={math.exp(m16):.4f} top1={t16}/{n} | "
            f"delta={m16-m17:+.6f}")
    for label in ENGINES:
        n, s, top1 = agg[label]
        lines.append(
            f"AGGREGATE {label} n={n} mean_nll={s/n:.6f} "
            f"ppl={math.exp(s/n):.4f} top1={top1}/{n}")
    dmean = agg["kvf16"][1] / agg["kvf16"][0] - \
        agg["v17"][1] / agg["v17"][0]
    lines += [
        f"delta mean_nll={dmean:+.6f} "
        f"ppl_ratio={math.exp(dmean):.4f}",
        f"per-token dnll median={statistics.median(dnll):+.4f} "
        f"mean_abs={statistics.mean(abs(x) for x in dnll):.4f} "
        f"max_abs={max(abs(x) for x in dnll):.4f} "
        f"sd={statistics.stdev(dnll):.4f} "
        f"se_mean={statistics.stdev(dnll)/math.sqrt(len(dnll)):.4f} "
        f"(autocorrelated: SE understates)",
        f"frac|dnll|>0.5="
        f"{sum(abs(x) > 0.5 for x in dnll)/len(dnll):.3f} "
        f"dnll<0 {sum(x < 0 for x in dnll)} "
        f"dnll>0 {sum(x > 0 for x in dnll)}",
        f"teacher-forced top1 agreement {agree}/{total} "
        f"= {agree/total:.3f}",
    ]
    out = "\n".join(lines) + "\n"
    open(os.path.join(HERE, "corpus_result.txt"), "w").write(out)
    print(out)


if __name__ == "__main__":
    main()
