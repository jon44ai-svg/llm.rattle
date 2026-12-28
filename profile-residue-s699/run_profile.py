#!/usr/bin/env python3
"""s699 serialized prof/ctl rounds pp128/gen128 --vnni auto [VM t1].
Shares are the claim under load>=2; absolutes labelled."""
import subprocess, os, re, json, statistics, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
M = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(HERE, "..", "engine-v20-residue",
                                 "ids_pp128.txt")).read().split())
ROUNDS = int(os.environ.get("ROUNDS", "5"))
MODE = os.environ.get("MODE", "auto")
SUFFIX = os.environ.get("SUFFIX", "")
PROF_ONLY = os.environ.get("PROF_ONLY") == "1"
def run(variant):
    r = subprocess.run(["taskset", "-c", "3", f"/tmp/profile-s699/engine_{variant}",
                        M, "--ids", IDS, "--gen", "128", "--vnni", MODE],
                       capture_output=True, text=True)
    out = r.stdout
    gen = [int(x) for x in re.findall(r"^gen \d+ (\d+)$", out, re.M)]
    sha = hashlib.sha256(",".join(map(str, gen)).encode()).hexdigest()[:12] \
        if gen else None
    # gen_sha as engine reports it if present, else ids hash note
    m = re.search(r"gen_sha[= ]([0-9a-f]{12})", out)
    pp = re.search(r"prefill_tok_s=([\d.]+)", out)
    dec = re.search(r"decode_tok_s=([\d.]+)", out)
    prof = {}
    for ph, name, ns in re.findall(r"^prof ([pd]) (\w+) ns=(\d+)$", out, re.M):
        prof[f"{ph}_{name}"] = int(ns)
    tu = {}
    m1 = re.search(r"prof tu_prefill bsum_ns=(-?\d+) body_ns=(-?\d+) calls=(-?\d+)", out)
    m2 = re.search(r"prof tu_decode head_ns=(-?\d+) body_ns=(-?\d+) calls=(-?\d+)", out)
    m3 = re.search(r"prof meta prefill_ns=(\d+) decode_ns=(\d+) decode_steps=(\d+)", out)
    if m1: tu["tu_prefill"] = dict(zip(["bsum", "body", "calls"], map(int, m1.groups())))
    if m2: tu["tu_decode"] = dict(zip(["head", "body", "calls"], map(int, m2.groups())))
    if m3: tu["meta"] = dict(zip(["prefill_ns", "decode_ns", "steps"], map(int, m3.groups())))
    dispatch = re.search(r"vnni.*decode=(\w+)", out)
    return {"variant": variant, "rc": r.returncode, "gen_n": len(gen),
            "gen_sha_reported": m.group(1) if m else None,
            "ids_sha256_12": sha, "ids_head": gen[:8],
            "pp_tok_s": float(pp.group(1)) if pp else None,
            "dec_tok_s": float(dec.group(1)) if dec else None,
            "dispatch": dispatch.group(1) if dispatch else None,
            "prof": prof, "tu": tu,
            "tail": out.strip().splitlines()[-3:]}
rows = []
if os.environ.get("SUMMARY_ONLY") == "1":
    rows = json.load(open(os.path.join(HERE, f"results{SUFFIX}.json")))
    ROUNDS = max(r["round"] for r in rows) + 1
print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
for i in range(0 if os.environ.get("SUMMARY_ONLY") == "1" else ROUNDS):
    order = ["prof"] if PROF_ONLY else (["prof", "ctl"] if i % 2 == 0 else ["ctl", "prof"])
    res = {}
    for v in order:
        res[v] = run(v); rows.append({"round": i, **res[v]})
        print(i, v, res[v]["pp_tok_s"], res[v]["dec_tok_s"],
              res[v]["gen_sha_reported"], res[v]["ids_sha256_12"],
              "load", open("/proc/loadavg").read().split()[0], flush=True)
    if not PROF_ONLY:
        print(i, "prof/ctl pp %.4f dec %.4f" % (
            res["prof"]["pp_tok_s"] / res["ctl"]["pp_tok_s"],
            res["prof"]["dec_tok_s"] / res["ctl"]["dec_tok_s"]), flush=True)
print("loadavg", open("/proc/loadavg").read().strip())
json.dump(rows, open(os.path.join(HERE, f"results{SUFFIX}.json"), "w"), indent=1)

prof_rows = [r for r in rows if r["variant"] == "prof" and r["prof"]]
def shares(key_prefix, total_key):
    keys = sorted({k for r in prof_rows for k in r["prof"]
                   if k.startswith(key_prefix)})
    out = {}
    for k in keys:
        vals = [100.0 * r["prof"][k] / r["tu"]["meta"][total_key]
                for r in prof_rows]
        out[k] = (statistics.median(vals), min(vals), max(vals))
    sums = [100.0 * sum(v for kk, v in r["prof"].items()
                        if kk.startswith(key_prefix))
            / r["tu"]["meta"][total_key] for r in prof_rows]
    out["_sum"] = (statistics.median(sums), min(sums), max(sums))
    return out
lines = []
for title, pre, tk in [("PREFILL pp128", "p_", "prefill_ns"),
                       ("DECODE gen128 ctx128-254", "d_", "decode_ns")]:
    lines.append(f"## {title} shares % [VM t1] median (range), n={len(prof_rows)}")
    for k, (med, lo, hi) in sorted(shares(pre, tk).items(),
                                   key=lambda kv: -kv[1][0]):
        lines.append(f"{k:22s} {med:6.2f}  ({lo:.2f}-{hi:.2f})")
    lines.append("")
# derived sub-shares
def derived(name, fn):
    vals = [fn(r) for r in prof_rows]
    lines.append(f"{name:44s} {statistics.median(vals):6.2f}  "
                 f"({min(vals):.2f}-{max(vals):.2f})")
lines.append("## derived %")
derived("prefill TU body+bsum / prefill",
        lambda r: 100*(r["tu"]["tu_prefill"]["body"]+r["tu"]["tu_prefill"]["bsum"])/r["tu"]["meta"]["prefill_ns"])
derived("prefill TU bsum / prefill",
        lambda r: 100*r["tu"]["tu_prefill"]["bsum"]/r["tu"]["meta"]["prefill_ns"])
derived("prefill act-transpose+alloc (mm-TU) / prefill",
        lambda r: 100*(r["prof"]["p_mm"]-r["tu"]["tu_prefill"]["body"]-r["tu"]["tu_prefill"]["bsum"])/r["tu"]["meta"]["prefill_ns"])
derived("prefill non-TU residue / prefill",
        lambda r: 100-100*(r["tu"]["tu_prefill"]["body"]+r["tu"]["tu_prefill"]["bsum"])/r["tu"]["meta"]["prefill_ns"])
derived("decode TU layer body / decode",
        lambda r: 100*r["tu"]["tu_decode"]["body"]/r["tu"]["meta"]["decode_ns"])
derived("decode TU head-argmax / decode",
        lambda r: 100*r["tu"]["tu_decode"]["head"]/r["tu"]["meta"]["decode_ns"])
derived("decode TU total (layer+head) / decode",
        lambda r: 100*(r["tu"]["tu_decode"]["body"]+r["tu"]["tu_decode"]["head"])/r["tu"]["meta"]["decode_ns"])
derived("decode glue by subtraction (mv+headseg-TU) / decode",
        lambda r: 100*(r["prof"]["d_mv"]+r["prof"]["d_mv_head"]
                       -r["tu"]["tu_decode"]["body"]-r["tu"]["tu_decode"]["head"])
        / r["tu"]["meta"]["decode_ns"])
derived("prefill quant+silu+qk pool / prefill",
        lambda r: 100*(r["prof"]["p_quant"]+r["prof"]["p_silu"]+r["prof"]["p_qk"])/r["tu"]["meta"]["prefill_ns"])
derived("decode quant pool (norm_quant+wo_down) / decode",
        lambda r: 100*(r["prof"]["d_norm_quant"]+r["prof"]["d_quant_wo_down"])/r["tu"]["meta"]["decode_ns"])
for v in [v for v in ["prof", "ctl"] if any(r["variant"]==v for r in rows)]:
    pp = [r["pp_tok_s"] for r in rows if r["variant"] == v]
    dec = [r["dec_tok_s"] for r in rows if r["variant"] == v]
    lines.append(f"{v} absolutes (steal-affected if load>=2): pp med "
                 f"{statistics.median(pp):.2f} dec med {statistics.median(dec):.2f}")
ratios_pp, ratios_dec = [], []
for i in range(0 if PROF_ONLY else ROUNDS):
    p = next(r for r in rows if r["round"] == i and r["variant"] == "prof")
    c = next(r for r in rows if r["round"] == i and r["variant"] == "ctl")
    ratios_pp.append(p["pp_tok_s"]/c["pp_tok_s"])
    ratios_dec.append(p["dec_tok_s"]/c["dec_tok_s"])
if ratios_pp:
    lines.append(f"paired prof/ctl pp median {statistics.median(ratios_pp):.4f} "
                 f"range {min(ratios_pp):.4f}-{max(ratios_pp):.4f}; dec median "
                 f"{statistics.median(ratios_dec):.4f} range "
                 f"{min(ratios_dec):.4f}-{max(ratios_dec):.4f}")
lines.append("gen_sha (sha256 ids[:12]): " + str({r["ids_sha256_12"] for r in rows})
             + " dispatch: " + str({r["dispatch"] for r in rows}))
summary = "\n".join(lines) + "\n"
open(os.path.join(HERE, f"summary{SUFFIX}.txt"), "w").write(summary)
print(summary)
