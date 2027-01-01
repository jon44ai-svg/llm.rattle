#!/usr/bin/env python3
"""s866 KL+paired spike [VM EPYC-9D25 t1]: alice tiled ctx2048,
KL pos1984..2047 arms f32/f16/q8/q8r16/q8r32 + paired AB/BA
decode ctx2048 f32 vs q8r32-emulation (hook cost only).
Hypotheses in README.md (committed before build/run).
Raw logs in ~/.llm-rattle-build/s866/raw (not committed)."""
import ast, hashlib, json, os, pathlib, statistics, subprocess
import numpy as np
HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.environ.get("BIN", os.path.expanduser(
    "~/.llm-rattle-build/s866/engine_s866"))
RAW = pathlib.Path(os.path.expanduser("~/.llm-rattle-build/s866/raw2"))
RAW.mkdir(parents=True, exist_ok=True)
POS = list(range(1984, 2048))
ALICE = ast.literal_eval(
    (HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
TEXT = (HERE.parent / "docs/DEAD-ENDS.md").read_text()[:8300]
print("loadavg", os.getloadavg(), flush=True)

def run_bin(args, timeout=1800):
    return subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                           "--load-threads", "1"] + args,
                          capture_output=True, text=True,
                          timeout=timeout)

def ours(name, args):
    out = RAW / f"ours_{name}.log"
    if not out.exists():
        with open(out, "w") as f:
            subprocess.run(["taskset", "-c", "3", BIN, MODEL,
                            "--load-threads", "1", "--raw",
                            "--prompt", TEXT, "--score",
                            "--attn", "simd"] + args,
                           stdout=f, stderr=subprocess.STDOUT,
                           timeout=1800, check=True)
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
    assert sorted(logits) == POS, (name, sorted(logits)[:5])
    lp = {}
    for pos in POS:
        x = logits[pos]; m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    print("ours", name, "done loadavg", os.getloadavg(), flush=True)
    return lp, nll

ARMS = {
    "f32": ["--kv", "f32"],
    "f16": ["--kv", "f16"],
    "q8": ["--kv", "f32", "--kvq", "1"],
    "q8r16": ["--kv", "f32", "--kvq", "3"],
    "q8r32": ["--kv", "f32", "--kvq", "4"],
}
lp, nll = {}, {}
for n, a in ARMS.items():
    lp[n], nll[n] = ours(n, a)

pp128 = (HERE.parent / "engine-v20-residue"
         / "ids_pp128.txt").read_text().split()
r = run_bin(["--ids", ",".join(pp128), "--gen", "128",
             "--chunk", "128", "--kv", "f32"])
gen = [l.split()[2] for l in r.stdout.splitlines()
       if l.startswith("gen ")]
pin = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
print("gen_sha pin", pin, "n", len(gen), "rc", r.returncode,
      flush=True)

def kl(p_lp, q_lp):
    p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

res = {"pos": [POS[0], POS[-1]], "loadavg_end": os.getloadavg(),
       "gen_sha_f32_pp128gen128": pin, "arms": {}}
ref = lp["f32"]
per_arm = {}
for name in ARMS:
    if name == "f32":
        continue
    per = {pos: kl(ref[pos], lp[name][pos]) for pos in POS}
    per_arm[name] = per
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
# paired per-pos KL differences (q8r32 vs q8, vs f16, vs q8r16)
for a, b in [("q8r32", "q8"), ("q8r32", "f16"), ("q8r32", "q8r16")]:
    d = np.array([per_arm[a][p] - per_arm[b][p] for p in POS])
    rec = {"mean_diff": float(d.mean()),
           "se": float(d.std(ddof=1) / np.sqrt(len(d))),
           "wins": int((d < 0).sum()), "n": len(d),
           "ratio_means": float(np.mean(list(per_arm[a].values())) /
                                np.mean(list(per_arm[b].values())))}
    res.setdefault("paired_kl", {})[f"{a}_vs_{b}"] = rec
    print(f"paired {a} vs {b}: diff={rec['mean_diff']:+.4f}"
          f"+-{rec['se']:.4f}SE wins={rec['wins']}/64 "
          f"ratio={rec['ratio_means']:.3f}", flush=True)

# paired AB/BA decode ctx2048: f32 vs q8r32-emulation (hook cost)
if os.environ.get("PHASE") == "kl":
    prev = json.loads((HERE / "results.json").read_text())
    res["paired_decode_ctx2048"] = prev["paired_decode_ctx2048"]
    (HERE / "results.json").write_text(json.dumps(res, indent=1))
    print("PHASE=kl: kept paired from run1, wrote results.json")
    raise SystemExit
prompt = ",".join(map(str, (ALICE * 8)[:2016]))
def decode(args):
    out = run_bin(["--ids", prompt, "--gen", "32"] + args).stdout
    for ln in out.splitlines():
        if ln.startswith("timing "):
            kv = dict(f.split("=", 1) for f in ln.split()[1:]
                      if "=" in f)
            return float(kv["decode_tok_s"])
    raise AssertionError(out[-400:])
ratios, rounds = [], []
for rnd in range(3):
    order = [("f32", ["--kv", "f32"]),
             ("q8r32", ["--kv", "f32", "--kvq", "4"])]
    if rnd % 2:
        order.reverse()
    got = {n: decode(a) for n, a in order}
    ratios.append(got["q8r32"] / got["f32"])
    rounds.append({"round": rnd, **got, "ratio": ratios[-1],
                   "loadavg": os.getloadavg()[0]})
    print(f"paired ctx2048 round{rnd} f32={got['f32']:.2f} "
          f"q8r32emu={got['q8r32']:.2f} ratio={ratios[-1]:.4f} "
          f"loadavg={os.getloadavg()}", flush=True)
res["paired_decode_ctx2048"] = {
    "rounds": rounds, "median_ratio": statistics.median(ratios),
    "note": "emulation hook cost only; reads f32 bytes, "
            "not real q8 storage speed (s778: 0.67x)"}
print("RESULT paired ctx2048 q8r32emu/f32 median="
      f"{statistics.median(ratios):.4f} ratios={ratios}")
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json loadavg", os.getloadavg())
