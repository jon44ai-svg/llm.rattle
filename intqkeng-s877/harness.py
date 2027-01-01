#!/usr/bin/env python3
"""s877 gates [VM t1 taskset cpu3, flock]: H1 pin, paired
decode ctx2048 f32/q8/intqk rotated 4 rounds, KL/NLL
pos1984..2047 teacher-forced (s866 TEXT prompt) f32/q8/intqk.
Hypotheses in README.md (committed before build/run).
Raw logs ~/.llm-rattle-build/s877/raw (not committed)."""
import ast, fcntl, hashlib, json, os, pathlib, statistics
import subprocess
import numpy as np

HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
BIN = os.environ.get("BIN", "/tmp/intqk-s877/engine_intqk")
RAW = pathlib.Path(os.path.expanduser("~/.llm-rattle-build/s877/raw"))
RAW.mkdir(parents=True, exist_ok=True)
POS = list(range(1984, 2048))
ALICE = ast.literal_eval(
    (HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
TEXT = (HERE.parent / "docs/DEAD-ENDS.md").read_text()[:8300]
ARMS = {"f32": ["--kv", "f32"], "q8": ["--kv", "q8"],
        "intqk": ["--kv", "intqk"]}

lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
print("waiting bench lock loadavg", os.getloadavg(), flush=True)
fcntl.flock(lock, fcntl.LOCK_EX)
print("lock held loadavg", os.getloadavg(), flush=True)


def run_bin(args, timeout=1800):
    return subprocess.run(
        ["taskset", "-c", "3", BIN, MODEL,
         "--load-threads", "1"] + args,
        capture_output=True, text=True, timeout=timeout)


def gen_sha(out):
    ids = [ln.split()[2] for ln in out.splitlines()
           if ln.startswith("gen ")]
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12], len(ids)


res = {"loadavg_start": os.getloadavg()}

# H1/H6 pin + Paris
pp128 = (HERE / "ids_pp128.txt").read_text().split()
for name, args in ARMS.items():
    r = run_bin(["--ids", ",".join(pp128), "--gen", "128"] + args)
    sha, n = gen_sha(r.stdout)
    res.setdefault("pp128gen128", {})[name] = {"sha": sha, "n": n,
                                               "rc": r.returncode}
    print("pin", name, sha, n, r.returncode, flush=True)
r = run_bin(["--kv", "intqk"])
res["paris_intqk"] = "Paris" in r.stdout
print("paris intqk", res["paris_intqk"], flush=True)

# Paired decode ctx2048, rotated order, 4 rounds
prompt = ",".join(map(str, (ALICE * 8)[:2016]))


def decode(args):
    out = run_bin(["--ids", prompt, "--gen", "32"] + args).stdout
    for ln in out.splitlines():
        if ln.startswith("timing "):
            kv = dict(f.split("=", 1) for f in ln.split()[1:]
                      if "=" in f)
            return float(kv["decode_tok_s"]), float(kv["prefill_tok_s"])
    raise AssertionError(out[-400:])


names = list(ARMS)
rounds = []
for rnd in range(4):
    order = names[rnd % 3:] + names[:rnd % 3]
    if rnd % 2:
        order.reverse()
    got = {n: decode(ARMS[n]) for n in order}
    rec = {"round": rnd, "order": order,
           **{n: {"dec": got[n][0], "pp": got[n][1]} for n in names},
           "intqk_over_f32": got["intqk"][0] / got["f32"][0],
           "intqk_over_q8": got["intqk"][0] / got["q8"][0],
           "q8_over_f32": got["q8"][0] / got["f32"][0],
           "loadavg": os.getloadavg()[0]}
    rounds.append(rec)
    print("paired", json.dumps(rec), flush=True)
res["paired_decode_ctx2048"] = {
    "rounds": rounds,
    "median_intqk_over_f32": statistics.median(
        r["intqk_over_f32"] for r in rounds),
    "median_intqk_over_q8": statistics.median(
        r["intqk_over_q8"] for r in rounds),
    "median_q8_over_f32": statistics.median(
        r["q8_over_f32"] for r in rounds)}
print("RESULT paired medians",
      res["paired_decode_ctx2048"]["median_intqk_over_f32"],
      res["paired_decode_ctx2048"]["median_intqk_over_q8"],
      res["paired_decode_ctx2048"]["median_q8_over_f32"], flush=True)


# KL/NLL teacher-forced pos1984..2047
def score_arm(name, args):
    out = RAW / f"score_{name}.log"
    if not out.exists():
        with open(out, "w") as f:
            subprocess.run(
                ["taskset", "-c", "3", BIN, MODEL,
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
            p = line.split()
            pos, base = int(p[1]), int(p[2])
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
        x = logits[pos]
        m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    print("score", name, "done loadavg", os.getloadavg(), flush=True)
    return lp, nll


lp, nll = {}, {}
for n, a in ARMS.items():
    lp[n], nll[n] = score_arm(n, a)
res["kl"] = {"pos": [POS[0], POS[-1]],
             "nll_mean_f32": float(np.mean([nll["f32"][p] for p in POS]))}
for name in ["q8", "intqk"]:
    per = {pos: float((np.exp(lp["f32"][pos]) *
                        (lp["f32"][pos] - lp[name][pos])).sum())
           for pos in POS}
    vals = list(per.values())
    rec = {"kl_mean": float(np.mean(vals)),
           "kl_median": float(np.median(vals)),
           "kl_max": float(max(vals)),
           "flips": int(sum(np.argmax(lp["f32"][p]) !=
                            np.argmax(lp[name][p]) for p in POS)),
           "nll_mean": float(np.mean([nll[name][p] for p in POS])),
           "kl_per_pos": {str(k): round(v, 6)
                          for k, v in per.items()}}
    res["kl"][name] = rec
    print(name, "KL mean", rec["kl_mean"], "median", rec["kl_median"],
          "max", rec["kl_max"], "flips", rec["flips"],
          "nll", rec["nll_mean"], flush=True)
res["kl"]["intqk_over_q8_kl"] = (res["kl"]["intqk"]["kl_mean"] /
                                 res["kl"]["q8"]["kl_mean"])
res["loadavg_end"] = os.getloadavg()
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json", flush=True)
