#!/usr/bin/env python3
"""s722 stack-gen KL parity vs shipped residue [VM t1]: s685 harness shape.
Full-logits --score dump copies of engine-v20-residue and
engine-v20-stack-gen (sources untouched, anchor-asserted transform),
32 alice positions 16..47, arms kv f32/f16 x attn simd,
--vnni auto. Exact candidate => KL 0.0 bitwise expected (H1).
Writes kl_results.json beside this file; raw logs in
$KL_WORK (default ~/workspace/kl-s722-work; /tmp tmpfs is
512M and 4 dump logs overflow it — s697 SIGILL/ENOSPC)."""
import ast, hashlib, json, os, pathlib, shutil, subprocess
import numpy as np

HERE = pathlib.Path(__file__).parent
ROOT = HERE.parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
POS = list(range(16, 48))
IDS = ast.literal_eval((ROOT / "archive/quality-kl/ggml_ids.txt").read_text())
WORK = pathlib.Path(os.environ.get(
    "KL_WORK", os.path.expanduser("~/workspace/kl-s722-work")))
WORK.mkdir(parents=True, exist_ok=True)

h = hashlib.sha256()
with open(MODEL, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print("model sha256", h.hexdigest(), "loadavg", os.getloadavg(), flush=True)
assert h.hexdigest().startswith("ac2d9771")

ANCHOR = """                println!("score pos={} tok={} target={} nll={:.6} top1={}",
                         pos, tok_id, target, nll, am);
"""

def build_dump(name, src):
    s = (ROOT / src / "engine.rt").read_text()
    assert s.count(ANCHOR) == 1, (name, s.count(ANCHOR))
    fmt16 = " ".join(["{:.6}"] * 16)
    args16 = ", ".join(f"logits[base + {i}]" for i in range(16))
    dump = ANCHOR + f"""                // s722 stack-gen KL parity: full raw logits pos 16..47.
                if pos >= 16 && pos <= 47 {{
                    println!("klpos pos={{}} lse={{:.6}} mx={{:.6}} vocab={{}}",
                             pos, mx + denom.ln(), mx, vocab);
                    let mut base = 0;
                    while base + 16 <= vocab {{
                        println!("L {{}} {{}} {fmt16}",
                                 pos, base, {args16});
                        base += 16;
                    }}
                    while base < vocab {{
                        println!("L1 {{}} {{}} {{:.6}}", pos, base,
                                 logits[base]);
                        base += 1;
                    }}
                }}
"""
    dst = WORK / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / src, dst,
                    ignore=shutil.ignore_patterns("*.log", "__pycache__",
                                                  "kl_results.json"))
    (dst / "engine.rt").write_text(s.replace(ANCHOR, dump))
    out = WORK / f"out-{name}"
    env = {**os.environ, "OUT": str(out)}
    subprocess.run(["python3", str(dst / "build.py")], check=True, env=env,
                   stdout=open(WORK / f"build-{name}.log", "w"),
                   stderr=subprocess.STDOUT)
    bins = list(out.glob("engine_*"))
    assert len(bins) == 1, bins
    print("built", name, bins[0], flush=True)
    return str(bins[0])

BINS = {n: build_dump(n, s) for n, s in
        [("residue", "engine-v20-residue"), ("stack", "engine-v20-stack-gen")]}

def ours(engine, name, args):
    out = WORK / f"ours_{engine}_{name}.log"
    if not out.exists():
        with open(out, "w") as f:
            subprocess.run(["taskset", "-c", "3", BINS[engine], MODEL,
                            "--score"] + args +
                           [",".join(map(str, IDS[:49])), "1"],
                           stdout=f, stderr=subprocess.STDOUT,
                           timeout=1800, check=True)
    logits, vocab = {}, None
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
    assert sorted(logits) == POS, (engine, name, sorted(logits))
    lp = {}
    for pos in POS:
        x = logits[pos]; m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    print("ours", engine, name, "done", flush=True)
    return lp

ARMS = {"f32_simd": ["--kv", "f32", "--vnni", "auto", "--attn", "simd"],
        "f16_simd": ["--kv", "f16", "--vnni", "auto", "--attn", "simd"]}
lp = {(e, n): ours(e, n, a) for e in BINS for n, a in ARMS.items()}

def kl(p_lp, q_lp):
    p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

res = {"pos": POS, "model_sha256": h.hexdigest(),
       "loadavg_end": os.getloadavg(), "pairs": {}}
for n in ARMS:
    for a, b in [("stack", "residue"), ("residue", "stack")]:
        per = {pos: kl(lp[(a, n)][pos], lp[(b, n)][pos]) for pos in POS}
        vals = sorted(per.values(), reverse=True)
        r = {"kl_mean": float(np.mean(list(per.values()))),
             "kl_max": float(vals[0]),
             "top4_share": float(sum(vals[:4]) / sum(vals)) if sum(vals) else 0.0,
             "flips": int(sum(np.argmax(lp[(a, n)][x]) !=
                              np.argmax(lp[(b, n)][x]) for x in POS)),
             "max_lp_diff": float(max(np.abs(lp[(a, n)][x] -
                                             lp[(b, n)][x]).max()
                                      for x in POS))}
        res["pairs"][f"{a}_{n}__{b}_{n}"] = r
        print(f"{a}_{n} || {b}_{n}: KL={r['kl_mean']:.3e} max={r['kl_max']:.3e} "
              f"flips={r['flips']} maxdiff={r['max_lp_diff']:.3e} "
              f"top4={r['top4_share']:.4f}", flush=True)
(HERE / ("kl_results_" + os.environ.get("RATTLE_BTILE","auto") + ".json")).write_text(json.dumps(res, indent=1) + "\n")
print("wrote kl_results.json loadavg", os.getloadavg())
