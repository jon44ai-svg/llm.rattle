#!/usr/bin/env python3
"""s780 sink-f16 KL [VM EPYC-9D25 t1]: simulated q8/q4 block-32
KV +- f16 sink, KL(f32||arm) alice pos16..47 + 256..287,
flips, NLL, gen_sha pin. Hypotheses in README (committed first).
Raw logs in ~/.llm-rattle-build/s780/raw (not committed;
/tmp tmpfs filled mid-run -> SIGILL, moved), regenerable."""
import ast, hashlib, json, os, pathlib, subprocess, time
import numpy as np
HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.environ.get("BIN", os.path.expanduser("~/.llm-rattle-build/s780/engine_s780"))
RAW = pathlib.Path(os.path.expanduser("~/.llm-rattle-build/s780/raw")); RAW.mkdir(exist_ok=True)
STRATA = {"pos16_47": list(range(16, 48)), "pos256_287": list(range(256, 288))}
POS = STRATA["pos16_47"] + STRATA["pos256_287"]
IDS = ast.literal_eval((HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
print("loadavg", os.getloadavg(), flush=True)

def run_arm(name):
    out = RAW / f"ours_{name}.log"
    if not out.exists():
        t0 = time.time()
        with open(out, "w") as f:
            subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                            "--load-threads", "1", "--score",
                            "--kv", name, ",".join(map(str, IDS[:289])), "1"],
                           stdout=f, stderr=subprocess.STDOUT,
                           timeout=1200, check=True)
        print(name, "run s", round(time.time() - t0, 1), flush=True)
    logits, vocab, nll = {}, None, {}
    for line in open(out):
        if line.startswith("klpos "):
            vocab = int(line.split("vocab=")[1])
        elif line.startswith("L "):
            p = line.split(); pos, base = int(p[1]), int(p[2])
            if pos in POS:
                logits.setdefault(pos, np.empty(vocab))
                v = np.array(p[3:], dtype=np.float64)
                logits[pos][base:base + len(v)] = v
        elif line.startswith("score "):
            kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
            if int(kv["pos"]) in POS:
                nll[int(kv["pos"])] = float(kv["nll"])
    assert sorted(logits) == POS, (name, sorted(logits)[:5], len(logits))
    lp = {}
    for pos in POS:
        x = logits[pos]; m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    return lp, nll

ARMS = ["f32", "q8sim", "q8sink4", "q8sink1", "q4sim", "q4sink4", "q4sink1"]
lp, nll = {}, {}
for n in ARMS:
    lp[n], nll[n] = run_arm(n)
    print("parsed", n, flush=True)

pp128 = (HERE.parent / "engine-v20-residue/ids_pp128.txt").read_text().split()
r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--load-threads", "1",
                    "--ids", ",".join(pp128), "--gen", "128",
                    "--chunk", "128", "--kv", "f32"],
                   capture_output=True, text=True, timeout=1200)
gen = [l.split()[2] for l in r.stdout.splitlines() if l.startswith("gen ")]
pin = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
print("gen_sha pin", pin, "n", len(gen), flush=True)

def kl(p_lp, q_lp):
    p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

res = {"machine": "VM EPYC-9D25 t1", "strata": {k: [v[0], v[-1]] for k, v in STRATA.items()},
       "gen_sha_f32_pp128gen128": pin, "loadavg_end": os.getloadavg(), "arms": {}}
for name in ARMS[1:]:
    rec = {}
    for sname, poss in STRATA.items():
        per = {pos: kl(lp["f32"][pos], lp[name][pos]) for pos in poss}
        vals = sorted(per.values(), reverse=True)
        rec[sname] = {
            "kl_mean": float(np.mean(list(per.values()))),
            "kl_median": float(np.median(list(per.values()))),
            "kl_max": float(max(per.values())),
            "kl_argmax_pos": int(max(per, key=per.get)),
            "top4_share": float(sum(vals[:4]) / sum(vals)),
            "flips": int(sum(np.argmax(lp["f32"][p]) != np.argmax(lp[name][p]) for p in poss)),
            "nll_mean": float(np.mean([nll[name][p] for p in poss])),
            "kl_per_pos": {str(k): v for k, v in per.items()},
        }
    res["arms"][name] = rec
    print(name, {s: (round(rec[s]["kl_mean"], 4), rec[s]["flips"]) for s in STRATA}, flush=True)
res["nll_f32"] = {s: float(np.mean([nll["f32"][p] for p in poss])) for s, poss in STRATA.items()}
for q in ("q8", "q4"):
    for sname in STRATA:
        a = res["arms"][f"{q}sim"][sname]["kl_mean"]
        for sink in ("sink4", "sink1"):
            b = res["arms"][f"{q}{sink}"][sname]["kl_mean"]
            res.setdefault("ratios", {})[f"{q}{sink}/{q}sim_{sname}"] = b / a
print("ratios", {k: round(v, 3) for k, v in res["ratios"].items()})
print("nll_f32", res["nll_f32"])
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json loadavg", os.getloadavg())
