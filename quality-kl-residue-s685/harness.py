#!/usr/bin/env python3
"""s685 KL parity [VM t1]: residue vs v20 vs ggml, 32 pos.
s630/s639 shape. Bins from build.sh in /tmp/kl-s685."""
import ast, hashlib, json, os, pathlib, subprocess, time, urllib.request
import numpy as np
HERE = pathlib.Path(__file__).parent
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
LL = os.path.expanduser("~/workspace/llm-test-vm/llama-b13368/llama-b13368")
POS = list(range(16, 48))
SUB8 = [16, 18, 20, 26, 30, 32, 40, 47]
IDS = ast.literal_eval((HERE.parent / "archive/quality-kl/ggml_ids.txt").read_text())
print("loadavg", os.getloadavg(), flush=True)
h = hashlib.sha256()
with open(MODEL, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print("model sha256", h.hexdigest(), flush=True)
assert h.hexdigest().startswith("ac2d9771")

BINS = {"v20": "/tmp/kl-s685/out-v20/engine_v20vnni",
        "residue": "/tmp/kl-s685/out-residue/engine_residue"}

def ours(engine, name, args):
    out = HERE / f"ours_{engine}_{name}.log"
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

def ggml(name, extra, port):
    cache = HERE / f"ggml_{name}.npz"
    if cache.exists():
        z = np.load(cache); return {int(k): z[k] for k in z.files}
    srv = subprocess.Popen(["taskset", "-c", "3", f"{LL}/llama-server",
                            "-m", MODEL, "-c", "512", "-t", "1",
                            "--port", str(port), "--host", "127.0.0.1"] + extra,
                           stdout=open(HERE / f"server_{name}.log", "w"),
                           stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                if b'"status":"ok"' in urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=2).read():
                    break
            except Exception:
                time.sleep(1)
        lp = {}
        for pos in POS:
            body = json.dumps({"prompt": IDS[:pos + 1], "n_predict": 1,
                               "n_probs": 151936, "temperature": 0,
                               "cache_prompt": False}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                                         body, {"Content-Type": "application/json"})
            resp = json.load(urllib.request.urlopen(req, timeout=600))
            tl = resp["completion_probabilities"][0]["top_logprobs"]
            assert len(tl) == 151936
            arr = np.empty(151936)
            for e in tl:
                arr[e["id"]] = e["logprob"]
            lp[pos] = arr
            print("ggml", name, pos, flush=True)
        np.savez_compressed(cache, **{str(k): v for k, v in lp.items()})
        return lp
    finally:
        srv.terminate()
        try: srv.wait(timeout=10)
        except Exception: srv.kill()

ARMS = {
    "f32_simd": ["--kv", "f32", "--vnni", "auto", "--attn", "simd"],
    "f32_exact": ["--kv", "f32", "--vnni", "auto", "--attn", "exact"],
    "f16_simd": ["--kv", "f16", "--vnni", "auto", "--attn", "simd"],
}
GGML = {
    "default": [],
    "f32kv_faoff": ["-ctk", "f32", "-ctv", "f32", "--flash-attn", "off"],
}
ours_lp = {(e, n): ours(e, n, a) for e in BINS for n, a in ARMS.items()}
ggml_lp = {n: ggml(n, a, 18200 + i) for i, (n, a) in enumerate(GGML.items())}

def kl(p_lp, q_lp):
    p = np.exp(p_lp); return float((p * (p_lp - q_lp)).sum())

def pair(p, q):
    per = {pos: kl(p[pos], q[pos]) for pos in POS}
    vals = sorted(per.values(), reverse=True)
    sub = [per[s] for s in SUB8]
    top20 = []
    for pos in POS:
        a = set(np.argpartition(-p[pos], 20)[:20].tolist())
        b = set(np.argpartition(-q[pos], 20)[:20].tolist())
        top20.append(len(a & b))
    worst = max(per, key=per.get)
    return {
        "kl_mean": float(np.mean(list(per.values()))),
        "kl_median": float(np.median(list(per.values()))),
        "kl_p95": float(np.percentile(list(per.values()), 95)),
        "kl_max": float(per[worst]), "kl_argmax_pos": int(worst),
        "kl_mean_sub8": float(np.mean(sub)),
        "kl_per_pos": {str(k): v for k, v in per.items()},
        "top4_share": float(sum(vals[:4]) / sum(vals)) if sum(vals) else 0.0,
        "flips": int(sum(np.argmax(p[x]) != np.argmax(q[x]) for x in POS)),
        "top1_agree": int(sum(np.argmax(p[x]) == np.argmax(q[x]) for x in POS)),
        "top20_overlap_mean": float(np.mean(top20)),
        "max_lp_diff": float(max(np.abs(p[x] - q[x]).max() for x in POS)),
    }

res = {"pos": POS, "sub8": SUB8, "loadavg_end": os.getloadavg(),
       "model_sha256": h.hexdigest(), "pairs": {}}
def add(name, p, q):
    res["pairs"][name] = pair(p, q)
    r = res["pairs"][name]
    print(f"{name:44s} KL={r['kl_mean']:.6f} p95={r['kl_p95']:.4f} "
          f"max={r['kl_max']:.4f}@{r['kl_argmax_pos']} flips={r['flips']} "
          f"top20={r['top20_overlap_mean']:.2f} maxdiff={r['max_lp_diff']:.6f}",
          flush=True)

for gn, g in ggml_lp.items():
    for e in BINS:
        for n in ARMS:
            add(f"ggml_{gn}__{e}_{n}", g, ours_lp[(e, n)])
for n in ARMS:
    add(f"residue_{n}__v20_{n}", ours_lp[("residue", n)], ours_lp[("v20", n)])
    add(f"v20_{n}__residue_{n}", ours_lp[("v20", n)], ours_lp[("residue", n)])
for e in BINS:
    add(f"{e}_f32_simd__{e}_f16_simd",
        ours_lp[(e, "f32_simd")], ours_lp[(e, "f16_simd")])
    add(f"{e}_f32_exact__{e}_f32_simd",
        ours_lp[(e, "f32_exact")], ours_lp[(e, "f32_simd")])
(HERE / "results.json").write_text(json.dumps(res, indent=1))
print("wrote results.json loadavg", os.getloadavg())
