#!/usr/bin/env python3
"""s778 gates [VM EPYC-9D25 t1, taskset -c 3]: identity (default
gen_sha unchanged), --score ppl/NLL f32 vs f16 vs q8, paired
AB/BA decode ctx512/2048 (prompt+gen), q8 vs f32 (+f16@2048)."""
import hashlib
import os
import statistics
import subprocess
import time

BIN = os.environ.get("BIN", "/tmp/s778-q8kv/engine_residue")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def run(args):
    # sibling night workers share this 4-core VM; wait for quiet
    # so paired ratios are not contention noise (labelled in README)
    t0 = time.time()
    while os.getloadavg()[0] > 2.2 and time.time() - t0 < 900:
        time.sleep(5)
    print(f"loadavg={os.getloadavg()[0]:.2f}", flush=True)
    r = subprocess.run(["taskset", "-c", "1", BIN, MODEL] + args,
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (args, r.stdout[-500:], r.stderr[-500:])
    return r.stdout


def gen_ids(out):
    return [ln.split()[2] for ln in out.splitlines()
            if ln.startswith("gen ")]


def sha(ids):
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]


PAIRED_ONLY = os.environ.get("PAIRED_ONLY")
ids128 = ",".join(open(os.path.join(
    ROOT, "engine-v20-residue/ids_pp128.txt")).read().split())
base = ids128.split(",")
for kv in ([] if PAIRED_ONLY else ["f32", "f16", "q8"]):
    out = run(["--ids", ids128, "--gen", "128", "--kv", kv])
    print(f"identity kv={kv} gen_sha={sha(gen_ids(out))} "
          f"n={len(gen_ids(out))}", flush=True)

text = open(os.path.join(ROOT, "bench-perplexity/text.txt")).read()
for kv in ([] if PAIRED_ONLY else ["f32", "f16", "q8"]):
    out = run(["--raw", "--prompt", text, "--score", "--kv", kv])
    ppl = [ln for ln in out.splitlines() if ln.startswith("ppl ")]
    print(f"score kv={kv} {ppl}", flush=True)


def decode_tok_s(out):
    for ln in out.splitlines():
        if ln.startswith("timing "):
            kv = dict(f.split("=", 1) for f in ln.split()[1:]
                      if "=" in f)
            assert int(kv["decode_steps"]) >= 30, ln
            return float(kv["decode_tok_s"])
    raise AssertionError(out[-400:])


import ast
alice = ast.literal_eval(open(os.path.join(
    ROOT, "archive/quality-kl/ggml_ids.txt")).read())
for ctx, rounds, others in [(512, 3, ["f32"]),
                            (2048, 3, ["f32"])]:
    gen = 32
    prompt = ",".join(map(str, (alice * 8)[:ctx - gen]))
    for other in others:
        ratios, agree = [], None
        for rnd in range(rounds):
            order = [other, "q8"] if rnd % 2 == 0 else ["q8", other]
            res = {}
            for kv in order:
                out = run(["--ids", prompt, "--gen", str(gen),
                           "--kv", kv])
                res[kv] = (decode_tok_s(out), gen_ids(out))
            ratios.append(res["q8"][0] / res[other][0])
            agree = sum(a == b for a, b in
                        zip(res["q8"][1], res[other][1]))
            print(f"ctx{ctx} vs {other} round{rnd} "
                  f"{other}={res[other][0]:.2f} q8={res['q8'][0]:.2f} "
                  f"ratio={ratios[-1]:.4f} gen_agree={agree}/{gen}",
                  flush=True)
        print(f"RESULT ctx{ctx} q8/{other} median="
              f"{statistics.median(ratios):.4f} "
              f"min={min(ratios):.4f} max={max(ratios):.4f} "
              f"rounds={rounds}", flush=True)
