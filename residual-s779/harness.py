#!/usr/bin/env python3
"""s779 KL spike [VM EPYC-9D25 t1]: alice pos64..127, arms
f32/f16/q8/q8r8/q8r16/q8r32/pck32/pck32r32. Exact full-vocab
KL(f32||arm), flips, NLL, analytic bytes/val. Hypotheses in
README.md (committed before build/run)."""
import ast, hashlib, json, os, pathlib, subprocess
import numpy as np
HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.environ.get("BIN", os.path.expanduser(
    "~/.llm-rattle-build/s779/engine_s779"))
POS = list(range(64, 128))
IDS = ast.literal_eval(
    (HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
print("loadavg", os.getloadavg(), flush=True)

def ours(name, args):
    out = HERE / f"ours_{name}.log"
    if not out.exists():
        with open(out, "w") as f:
            subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                            "--load-threads", "1", "--score",
                            "--attn", "simd"] + args +
                           [",".join(map(str, IDS[:192])), "1"],
                           stdout=f, stderr=subprocess.STDOUT,
                           timeout=1200, check=True)
    logits, vocab, nll = {}, None, {}
    for line in open(out):
        if line.startswith("klpos "):
            vocab = int(dict(x.split("=") for x in
                             line.split()[1:])["vocab"])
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
    "f32": ["--kv", "f32"],
    "f16": ["--kv", "f16"],
    "q8": ["--kv", "f32", "--kvq", "1"],
    "q8r8": ["--kv", "f32", "--kvq", "2"],
    "q8r16": ["--kv", "f32", "--kvq", "3"],
    "q8r32": ["--kv", "f32", "--kvq", "4"],
    "pck32": ["--kv", "f32", "--kvq", "5"],
    "pck32r32": ["--kv", "f32", "--kvq", "6"],
}
lp, nll = {}, {}
for n, a in ARMS.items():
    lp[n], nll[n] = ours(n, a)

pp128 = (HERE.parent / "engine-v20-residue"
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

res = {"pos": [POS[0], POS[-1]], "loadavg_end": os.getloadavg(),
       "gen_sha_f32_pp128gen128": pin, "arms": {}}
ref = lp["f32"]
for name in ARMS:
    if name == "f32":
        continue
    per = {pos: kl(ref[pos], lp[name][pos]) for pos in POS}
    vals = sorted(per.values(), reverse=True)
    rec = {
        "kl_mean": float(np.mean(list(per.values()))),
        "kl_median": float(np.median(list(per.values()))),
        "kl_max": float(max(per.values())),
        "kl_argmax_pos": int(max(per, key=per.get)),
        "top4_share": float(sum(vals[:4]) / sum(vals)),
        "flips": int(sum(np.argmax(ref[p]) != np.argmax(lp[name][p])
                         for p in POS)),
        "nll_mean": float(np.mean([nll[name][p] for p in POS])),
        "kl_per_pos": {str(k): round(v, 6) for k, v in per.items()},
    }
    res["arms"][name] = rec
    print(f"{name}: KL mean={rec['kl_mean']:.4f} "
          f"median={rec['kl_median']:.4f} max={rec['kl_max']:.4f}"
          f"@pos{rec['kl_argmax_pos']} top4={rec['top4_share']:.3f} "
          f"flips={rec['flips']}/64 nll={rec['nll_mean']:.4f}",
          flush=True)
res["nll_mean_f32"] = float(np.mean([nll["f32"][p] for p in POS]))
print("nll f32", res["nll_mean_f32"])
# analytic bytes/val (K+V avg) at ctx sweep
def bpv(arm, ctx):
    q8, f16 = 1.0625, 2.0
    if arm == "f16": return f16
    if arm == "q8": return q8
    if arm.startswith("q8r"):
        w = int(arm[3:]); return q8 + (f16 - q8) * min(w, ctx) / ctx
    if arm == "pck32":  # K: q8+scale/group + resid<32 avg16; V q8
        k = q8 + 2.0 / 32 + (f16 - q8) * 16 / ctx
        return (k + q8) / 2
    if arm == "pck32r32":
        k = q8 + 2.0 / 32 + (f16 - q8) * 16 / ctx
        v = q8 + (f16 - q8) * min(32, ctx) / ctx
        return (k + v) / 2
res["bytes_per_val"] = {a: {str(c): round(bpv(a, c), 4)
                            for c in (128, 1024, 4096, 32768)}
                        for a in ARMS if a != "f32"}
print(json.dumps(res["bytes_per_val"], indent=1))
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json loadavg", os.getloadavg())
