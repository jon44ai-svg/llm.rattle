#!/usr/bin/env python3
"""s639 KL f16 vs f32 [VM t1]: ours-only, shipped decode2 +
full-logits --score dump (s630 shape), alice pos16..47 (32),
arms kv f32/f16 x attn simd/exact. Exact full-vocab KL both
directions, flips, top-token gap, max lp diff, score NLL.
Hypotheses in README.md (committed before any run)."""
import ast, hashlib, json, os, pathlib, subprocess
import numpy as np
HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.environ.get("BIN", os.path.expanduser("~/workspace/.llm-rattle-build/s639/engine_s639"))
POS = list(range(16, 48))
IDS = ast.literal_eval(
    (HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
print("loadavg", os.getloadavg(), flush=True)

def ours(name, args):
    out = HERE / f"ours_{name}.log"
    if not out.exists():
        with open(out, "w") as f:
            subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                            "--load-threads", "1", "--score"] + args +
                           [",".join(map(str, IDS[:49])), "1"],
                           stdout=f, stderr=subprocess.STDOUT,
                           timeout=1200, check=True)
    logits, vocab, nll = {}, None, {}
    for line in open(out):
        if line.startswith("klpos "):
            kv = dict(x.split("=") for x in line.split()[1:])
            vocab = int(kv["vocab"])
        elif line.startswith("L "):
            p = line.split(); pos, base = int(p[1]), int(p[2])
            if pos in POS:
                logits.setdefault(pos, np.empty(vocab))
                v = np.array(p[3:], dtype=np.float64)
                logits[pos][base:base + len(v)] = v
        elif line.startswith("score "):
            kv = dict(x.split("=", 1) for x in line.split()[1:]
                      if "=" in x)
            if int(kv["pos"]) in POS:
                nll[int(kv["pos"])] = float(kv["nll"])
    assert sorted(logits) == POS, (name, sorted(logits))
    lp = {}
    for pos in POS:
        x = logits[pos]; m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    print("ours", name, "done", flush=True)
    return lp, nll

ARMS = {
    "f32_simd": ["--kv", "f32", "--attn", "simd"],
    "f16_simd": ["--kv", "f16", "--attn", "simd"],
    "f32_exact": ["--kv", "f32", "--attn", "exact"],
    "f16_exact": ["--kv", "f16", "--attn", "exact"],
}
lp, nll = {}, {}
for n, a in ARMS.items():
    lp[n], nll[n] = ours(n, a)

# gen_sha pin on dump binary (dump is score-only): pp128/gen128 f32
pp128 = (HERE.parent / "engine-v19-kvauto-decode2"
         / "ids_pp128.txt").read_text().split()
r = subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                    "--load-threads", "1", "--ids", ",".join(pp128),
                    "--gen", "128", "--chunk", "128", "--kv", "f32"],
                   capture_output=True, text=True, timeout=1200)
gen = [l.split()[2] for l in r.stdout.splitlines()
       if l.startswith("gen ")]
pin = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
print("gen_sha pin", pin, "n", len(gen), "rc", r.returncode, flush=True)

def kl(p_lp, q_lp):
    p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

res = {"pos": POS, "loadavg_end": os.getloadavg(),
       "gen_sha_f32_pp128gen128": pin, "pairs": {}}
for attn in ("simd", "exact"):
    a, b = lp[f"f32_{attn}"], lp[f"f16_{attn}"]
    for label, p, q in ((f"KL(f32||f16)_{attn}", a, b),
                        (f"KL(f16||f32)_{attn}", b, a)):
        per = {pos: kl(p[pos], q[pos]) for pos in POS}
        vals = sorted(per.values(), reverse=True)
        gaps = {pos: float(a[pos][int(np.argmax(a[pos]))]
                           - b[pos][int(np.argmax(a[pos]))])
                for pos in POS}
        rec = {
            "kl_mean": float(np.mean(list(per.values()))),
            "kl_median": float(np.median(list(per.values()))),
            "kl_max": float(max(per.values())),
            "kl_argmax_pos": int(max(per, key=per.get)),
            "kl_per_pos": {str(k): v for k, v in per.items()},
            "top4_share": float(sum(vals[:4]) / sum(vals)),
            "flips": int(sum(np.argmax(a[p_]) != np.argmax(b[p_])
                             for p_ in POS)),
            "f32_top_lp_gap_f16": {str(k): v for k, v in gaps.items()},
            "max_abs_lp_diff": float(max(
                np.abs(a[p_] - b[p_]).max() for p_ in POS)),
        }
        res["pairs"][label] = rec
        print(f"{label}: mean={rec['kl_mean']:.4f} "
              f"median={rec['kl_median']:.4f} max={rec['kl_max']:.4f}"
              f"@pos{rec['kl_argmax_pos']} top4={rec['top4_share']:.3f} "
              f"flips={rec['flips']}/32 "
              f"maxdiff={rec['max_abs_lp_diff']:.3f}", flush=True)
for n in ARMS:
    res.setdefault("score_nll_mean_16_47", {})[n] = float(
        np.mean([nll[n][p] for p in POS]))
    print("nll", n, res["score_nll_mean_16_47"][n], flush=True)
# s630 8-pos subset for direct comparison
sub = [16, 18, 20, 26, 30, 32, 40, 47]
for label in res["pairs"]:
    per = res["pairs"][label]["kl_per_pos"]
    res["pairs"][label]["kl_mean_s630_8pos"] = float(
        np.mean([per[str(p)] for p in sub]))
    print(label, "s630-8pos mean",
          round(res["pairs"][label]["kl_mean_s630_8pos"], 4), flush=True)
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json loadavg", os.getloadavg())
