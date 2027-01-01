#!/usr/bin/env python3
"""Qwen4 C7 (s850) Jon-run package: 3450U / 16 GB, WSL2 (Linux).

Stepped, resumable, heartbeat every 10 s. Steps:
 0 preflight  cpu flags (AVX2 req, VNNI/AVX512 recorded), RAM, disk,
              WSL memory cap warning
 1 model      verify sha256 of the 3 pinned shards; --download-model
              fetches them from the pinned HF revision first
              (32.9 GB; skip if already present+verified)
 2 build      vendored OpenRattle f7dca19 (tools/fetch_openrattle.sh,
              sha-pinned release assets) + engine-qwen4/build.sh;
              ggml llama-b13368 tarball sha-pinned
 3 plan       candidate --plan + --rss-cap-bytes (named reject gate)
 4 paris      candidate Paris t4 shelf 8 GiB, gen ids vs pod verdict
 5 bench      pp128/tg32 x5 rounds, threads 4,1, candidate
              --bench-stdin interleaved with llama-bench, order
              alternating by round (pod_final protocol, t8->t4)
 6 mmlu       OPTIONAL (--mmlu N, default off): frozen subset prefix
              N, candidate --score-batch + ggml letter scoring
Export: <out>/summary.json schema c7-3450u-log/1 + raw logs;
send the whole <out> dir (tar.gz printed at end) back to Quill.
--dry-run: synthetic stubs, no model/network; exercises every
parser + the export format (CI gate check_c7.py uses it).
No numbers here are Jon's until he runs it: label [3450U tN] only
from his summary.json.
"""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GIB = 1024 ** 3
SHELF = 8 * GIB
RSS_CAP = 12 * GIB
PARIS_IDS = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310,
             974, 13, 248046, 198, 248045, 846, 198, 3710, 369,
             279, 6511, 314, 9338, 30, 248046, 198, 248045,
             74455, 198, 248068, 248069]
PARIS_WANT = [760, 6511, 314, 9338, 369, 11751, 13, 248046]
HF = ("https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/"
      "3491e7cd686ae33d406931faf76db98fc6cb9c06/")
SHARDS = [
    ("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10948032,
     "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"),
    ("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 27989660224,
     "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"),
    ("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4897230240,
     "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"),
]
LLAMA_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/"
             "b13368/llama-b13368-bin-ubuntu-x64.tar.gz")
LLAMA_SHA = "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"
OPENRATTLE_PIN = "f7dca19eebf4b7552fce66cf3fc13e86b7353dfb"

S = {"schema": "c7-3450u-log/1", "steps": {}, "label": None}
OUT = None
T0 = time.time()


def log(msg):
    print(f"[c7 +{time.time()-T0:7.1f}s] {msg}", flush=True)


def save():
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(S, f, indent=1)


def step(name, fn):
    log(f"step {name} ...")
    t = time.time()
    try:
        v = fn()
        S["steps"][name] = {"ok": True, "wall_s": round(time.time() - t, 1),
                            "value": v}
        log(f"step {name} ok ({time.time()-t:.0f}s)")
    except Exception as e:  # record + stop: later steps depend on it
        S["steps"][name] = {"ok": False,
                            "wall_s": round(time.time() - t, 1),
                            "error": str(e)[:2000]}
        save()
        raise
    save()
    return v


def run(cmd, timeout, env=None):
    """Run with 10 s heartbeat; return CompletedProcess (text)."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, env=env)
    peak = [0]

    def watch():
        while p.poll() is None:
            try:
                for ln in open(f"/proc/{p.pid}/status"):
                    if ln.startswith("VmHWM:"):
                        peak[0] = max(peak[0], int(ln.split()[1]) * 1024)
            except OSError:
                pass
            time.sleep(2)

    threading.Thread(target=watch, daemon=True).start()
    t = time.time()
    while True:
        try:
            out, err = p.communicate(timeout=10)
            break
        except subprocess.TimeoutExpired:
            if time.time() - t > timeout:
                p.kill()
                raise TimeoutError(f"{cmd[0]} > {timeout}s, killed")
            log(f"  ... {os.path.basename(cmd[0])} "
                f"{time.time()-t:.0f}s peak_rss={peak[0]/GIB:.2f}GiB")
    r = subprocess.CompletedProcess(cmd, p.returncode, out, err)
    r.peak_rss = peak[0]
    return r


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 ** 2), b""):
            h.update(chunk)
    return h.hexdigest()


def preflight(dry):
    info = {"platform": platform.platform(),
            "machine": platform.machine()}
    flags = ""
    if os.path.exists("/proc/cpuinfo"):
        txt = open("/proc/cpuinfo").read()
        for ln in txt.splitlines():
            if ln.startswith("model name"):
                info["cpu_model"] = ln.split(":", 1)[1].strip()
                break
        for ln in txt.splitlines():
            if ln.startswith("flags"):
                flags = ln
                break
    info["avx2"] = " avx2 " in flags
    info["avx512f"] = " avx512f " in flags
    info["vnni"] = "avx_vnni" in flags or "avx512_vnni" in flags
    if os.path.exists("/proc/meminfo"):
        for ln in open("/proc/meminfo"):
            k = ln.split(":")[0]
            if k in ("MemTotal", "MemAvailable", "SwapTotal"):
                info[k + "_kb"] = int(ln.split()[1])
    info["wsl"] = "microsoft" in platform.release().lower()
    if not dry:
        if not info["avx2"]:
            raise RuntimeError("preflight: no AVX2 in cpu flags")
        if info.get("MemTotal_kb", 0) < 11 * 1024 ** 2:
            raise RuntimeError(
                "preflight: MemTotal < 11 GiB — WSL2 default cap is "
                "50% RAM; set .wslconfig [wsl2] memory=12GB swap=0, "
                "wsl --shutdown, rerun")
        if info.get("MemAvailable_kb", 0) < 11 * 1024 ** 2:
            log("WARNING MemAvailable < 11 GiB: close Windows apps; "
                "bench RSS/shelf will page")
    S["label"] = f"[3450U tN] cpu={info.get('cpu_model', '?')}"
    return info


def model_step(model_dir, download, dry):
    if dry:
        return {"dry_run": True}
    os.makedirs(model_dir, exist_ok=True)
    out = {}
    for name, size, want in SHARDS:
        dest = os.path.join(model_dir, name)
        if not (os.path.exists(dest) and os.path.getsize(dest) == size):
            if not download:
                raise RuntimeError(
                    f"model shard missing/wrong size: {dest} "
                    f"(want {size} B). Rerun with --download-model "
                    f"(32.9 GB from pinned HF rev) or copy shards "
                    f"into {model_dir} (USB/LAN; sha verified next)")
            log(f"downloading {name} ({size/GIB:.1f} GiB) ...")
            r = run(["curl", "-fL", "--retry", "3", "-o",
                     dest + ".part", HF + name], 6 * 3600)
            if r.returncode != 0:
                raise RuntimeError(f"download {name}: {r.stderr[-400:]}")
            os.replace(dest + ".part", dest)
        got = sha256(dest)
        out[name] = {"size": os.path.getsize(dest), "sha256": got,
                     "ok": got == want}
        if got != want:
            raise RuntimeError(f"sha256 mismatch {name}: {got} != {want}")
        log(f"sha256 ok {name}")
    return out


def build_step(work, dry):
    if dry:
        return {"dry_run": True}
    cand = os.path.join(ROOT, "engine-qwen4", "engine_qwen4")
    if not os.path.exists(cand):
        orr = os.path.join(work, "openrattle")
        r = run(["bash", os.path.join(ROOT, "tools",
                                      "fetch_openrattle.sh"),
                 OPENRATTLE_PIN, orr, "library"], 900)
        if r.returncode != 0:
            raise RuntimeError(f"fetch_openrattle: {r.stderr[-600:]}")
        env = dict(os.environ, OPENRATTLE_ROOT=os.path.join(orr, "rattle"))
        r = run(["bash", os.path.join(ROOT, "engine-qwen4", "build.sh")],
                900, env=env)
        open(os.path.join(OUT, "candidate-build.log"), "w").write(
            r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"candidate build rc={r.returncode}")
    lldir = None
    for base, _d, files in os.walk(work):
        if "llama-bench" in files:
            lldir = base
    if lldir is None:
        tgz = os.path.join(work, "llama-b13368.tar.gz")
        if not (os.path.exists(tgz) and sha256(tgz) == LLAMA_SHA):
            r = run(["curl", "-fL", "--retry", "3", "-o", tgz,
                     LLAMA_URL], 900)
            if r.returncode != 0 or sha256(tgz) != LLAMA_SHA:
                raise RuntimeError("llama-b13368 download/sha failed")
        r = run(["tar", "xzf", tgz, "-C", work], 300)
        if r.returncode != 0:
            raise RuntimeError(f"llama tar: {r.stderr[-300:]}")
        for base, _d, files in os.walk(work):
            if "llama-bench" in files:
                lldir = base
    if lldir is None:
        raise RuntimeError("llama-bench not found after extract")
    return {"candidate": cand, "llama_dir": lldir,
            "candidate_sha256": sha256(cand)}


def paris_step(cand, s1, dry):
    cmd = [cand, s1, ",".join(map(str, PARIS_IDS)), "8", "--prefill",
           "--threads", "4", "--shelf-bytes", str(SHELF),
           "--rss-cap-bytes", str(RSS_CAP), "--heartbeat"]
    r = run(cmd, 1800)
    open(os.path.join(OUT, "candidate-paris.log"), "w").write(
        r.stdout + "\n--- stderr ---\n" + r.stderr)
    gen = [int(x.split()[2]) for x in r.stdout.splitlines()
           if x.startswith("gen ")]
    return {"rc": r.returncode, "gen_ids": gen, "want": PARIS_WANT,
            "paris_exact": gen == PARIS_WANT,
            "peak_rss_bytes": r.peak_rss,
            "stderr_tail": r.stderr[-800:]}


def ggml_unit(lldir, s1, threads):
    r = run([os.path.join(lldir, "llama-bench"), "-m", s1, "-p", "128",
             "-n", "32", "-r", "1", "-t", str(threads), "-ngl", "0",
             "--no-warmup", "--repack", "0", "-lm", "mmap",
             "-lzm", "on", "-o", "json"], 3600)
    if r.returncode != 0:
        raise RuntimeError(f"llama-bench t{threads}: {r.stderr[-400:]}")
    pp = tg = None
    for x in json.loads(r.stdout):
        if x.get("n_prompt") == 128:
            pp = x.get("avg_ts")
        if x.get("n_gen") == 32:
            tg = x.get("avg_ts")
    return {"pp128_tok_s": pp, "tg32_tok_s": tg,
            "peak_rss_bytes": r.peak_rss}


def bench_step(cand, s1, lldir, rounds):
    prompt = ",".join(map(str, PARIS_IDS))
    cmd = [cand, s1, prompt, "--bench", "--bench-rounds", str(rounds),
           "--bench-threads", "4,1", "--bench-stdin",
           "--shelf-bytes", str(SHELF),
           "--rss-cap-bytes", str(RSS_CAP)]
    errf = open(os.path.join(OUT, "candidate-bench.stderr.log"), "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=errf,
                            text=True, bufsize=1)
    units = []
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            ev = json.loads(line)
            if ev["mode"] == "bench-done":
                break
            if ev["mode"] != "bench-ready":
                S.setdefault("bench_events", []).append(ev)
                continue
            rnd, t = ev["round"], ev["threads"]
            unit = {"round": rnd, "threads": t}

            def cand_unit():
                proc.stdin.write("go\n")
                proc.stdin.flush()
                while True:
                    ln = proc.stdout.readline()
                    if not ln:
                        raise RuntimeError("candidate bench EOF")
                    m = json.loads(ln)
                    if m["mode"] == "bench-round":
                        return m

            if rnd % 2 == 1:  # alternate order vs thermal drift
                unit["ggml"] = ggml_unit(lldir, s1, t)
                unit["cand"] = cand_unit()
            else:
                unit["cand"] = cand_unit()
                unit["ggml"] = ggml_unit(lldir, s1, t)
            units.append(unit)
            log(f"bench r{rnd} t{t}: cand pp="
                f"{unit['cand'].get('pp128_tok_s')} tg32="
                f"{unit['cand'].get('tg32_tok_s')} ggml pp="
                f"{unit['ggml']['pp128_tok_s']} tg32="
                f"{unit['ggml']['tg32_tok_s']}")
            S["bench_units_partial"] = units
            save()
    finally:
        if proc.poll() is None:
            proc.kill()
        errf.close()
    summary = {}
    for t in (4, 1):
        us = [u for u in units if u["threads"] == t]
        if not us:
            continue

        def med(get):
            vals = [get(u) for u in us if get(u)]
            return statistics.median(vals) if vals else None

        def spread(get):
            vals = sorted(get(u) for u in us if get(u))
            if len(vals) < 4:
                return None
            q = statistics.quantiles(vals, n=4)
            return (q[2] - q[0]) / statistics.median(vals)

        cpp = med(lambda u: u["cand"].get("pp128_tok_s"))
        gpp = med(lambda u: u["ggml"]["pp128_tok_s"])
        ctg = med(lambda u: u["cand"].get("tg32_tok_s"))
        gtg = med(lambda u: u["ggml"]["tg32_tok_s"])
        summary[str(t)] = {
            "rounds": len(us), "cand_pp128_median": cpp,
            "ggml_pp128_median": gpp,
            "pp_ratio": cpp / gpp if cpp and gpp else None,
            "cand_tg32_median": ctg, "ggml_tg32_median": gtg,
            "tg32_ratio": ctg / gtg if ctg and gtg else None,
            "cand_pp_aa_iqr_over_median": spread(
                lambda u: u["cand"].get("pp128_tok_s")),
            "ggml_pp_aa_iqr_over_median": spread(
                lambda u: u["ggml"]["pp128_tok_s"]),
            "cand_tg_aa_iqr_over_median": spread(
                lambda u: u["cand"].get("tg32_tok_s")),
            "ggml_tg_aa_iqr_over_median": spread(
                lambda u: u["ggml"]["tg32_tok_s"])}
    return {"units": units, "summary": summary,
            "label": "[3450U t4/t1 pp128/tg32 paired interleaved]"}


def mmlu_step(cand, s1, lldir, work, n):
    """Optional letter subset: freeze via ggml server (s742 tooling),
    candidate score-batch, ggml letter logits, paired accuracy."""
    sys.path.insert(0, os.path.join(ROOT, "qwen4-final-s742"))
    import mmlu_subset  # noqa: E402
    ds = mmlu_subset.DATASET
    parquet = os.path.join(work, "mmlu-pro-test.parquet")
    if not (os.path.exists(parquet) and sha256(parquet) == ds["sha256"]):
        url = (f"https://huggingface.co/datasets/{ds['repo']}/resolve/"
               f"{ds['rev']}/{ds['file']}")
        r = run(["curl", "-fL", "--retry", "3", "-o", parquet, url], 900)
        if r.returncode != 0 or sha256(parquet) != ds["sha256"]:
            raise RuntimeError("MMLU parquet download/sha failed")
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        r = run([sys.executable, "-m", "pip", "install", "--quiet",
                 "pyarrow"], 900)
        if r.returncode != 0:
            raise RuntimeError("pip install pyarrow failed")
    srv_log = open(os.path.join(OUT, "ggml-server.log"), "w")
    srv = subprocess.Popen(
        [os.path.join(lldir, "llama-server"), "-m", s1, "-c", "1024",
         "-t", "4", "-ngl", "0", "--offline", "--no-warmup",
         "--reasoning", "off", "--no-repack", "-lm", "mmap",
         "-lzm", "on", "--fit", "off", "--host", "127.0.0.1",
         "--port", "18299"], stdout=srv_log, stderr=subprocess.STDOUT)
    try:
        t = time.time()
        while True:
            if srv.poll() is not None:
                raise RuntimeError("llama-server exited early")
            try:
                with urllib.request.urlopen(
                        "http://127.0.0.1:18299/health", timeout=5):
                    break
            except Exception:
                if time.time() - t > 1800:
                    raise TimeoutError("llama-server health > 1800s")
                log("  ... llama-server loading")
                time.sleep(10)
        prompts_all = os.path.join(OUT, "mmlu-prompts.jsonl")
        if not os.path.exists(prompts_all):
            r = run([sys.executable,
                     os.path.join(ROOT, "qwen4-final-s742",
                                  "mmlu_subset.py"),
                     "--parquet", parquet,
                     "--server", "http://127.0.0.1:18299",
                     "--out", prompts_all, "--meta",
                     os.path.join(OUT, "mmlu-subset.json")], 3600)
            if r.returncode != 0:
                raise RuntimeError(f"mmlu_subset: {r.stderr[-600:]}")
        prompts = [json.loads(x) for x in open(prompts_all)][:n]
        psub = os.path.join(OUT, f"mmlu-prompts-{n}.jsonl")
        with open(psub, "w") as f:
            for row in prompts:
                f.write(json.dumps(row) + "\n")
        # ggml letter logits while server is up
        ggml_rows = []
        for row in prompts:
            body = json.dumps({"prompt": row["ids"], "n_predict": 1,
                               "n_probs": 2048, "temperature": 0,
                               "cache_prompt": True}).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:18299/completion", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as resp:
                comp = json.load(resp)
            probs = comp.get("completion_probabilities") or []
            top = {e["id"]: e["logprob"] for e in
                   (probs[0].get("top_logprobs") or [])} if probs else {}
            ggml_rows.append({"qid": row["qid"], "letter_logits":
                              [top.get(l) for l in mmlu_subset.LETTER_IDS]})
            log(f"  ggml mmlu {len(ggml_rows)}/{n}")
    finally:
        srv.terminate()
        srv_log.close()
    with open(os.path.join(OUT, "mmlu-ggml-scores.jsonl"), "w") as f:
        for row in ggml_rows:
            f.write(json.dumps(row) + "\n")
    scores = os.path.join(OUT, "mmlu-candidate-scores.jsonl")
    r = run([cand, s1, "--score-batch", psub, "--out", scores,
             "--threads", "4", "--shelf-bytes", str(SHELF),
             "--rss-cap-bytes", str(RSS_CAP), "--heartbeat",
             "--resume"], 7200)
    if r.returncode != 0:
        raise RuntimeError(f"score-batch rc={r.returncode}: "
                           f"{r.stderr[-600:]}")
    cand_rows = {json.loads(x)["qid"]: json.loads(x)
                 for x in open(scores)}
    ans = {row["qid"]: row["answer_index"] for row in prompts}

    def acc(rows, key):
        ok = tot = 0
        for qid, a in ans.items():
            lg = rows.get(qid, {}).get(key)
            if lg and all(v is not None for v in lg):
                tot += 1
                ok += max(range(len(lg)), key=lambda i: lg[i]) == a
        return {"correct": ok, "n": tot}

    return {"n": n,
            "candidate_letter_acc": acc(cand_rows, "letter_logits"),
            "ggml_letter_acc": acc(
                {r["qid"]: r for r in ggml_rows}, "letter_logits"),
            "note": "subset+letter-logit+no-CoT != published MMLU-Pro"}


STUB_CAND = """#!/usr/bin/env python3
import json,sys
a=sys.argv[1:]
if "--plan" in a:
    print("plan shards=3 tensors=882 shelf_cap_bytes=8589934592")
    print("plan resident tensors=760 bytes=2706838016")
    sys.exit(0)
if "--bench" in a:
    print(json.dumps({"mode":"bench-start","threads":[4,1]}),flush=True)
    for rnd in (1,2):
        for t in (4,1):
            print(json.dumps({"mode":"bench-ready","round":rnd,
                              "threads":t}),flush=True)
            sys.stdin.readline()
            print(json.dumps({"mode":"bench-round","round":rnd,
                "threads":t,"pp128_tok_s":2.0,"tg32_tok_s":1.0}),
                flush=True)
    print(json.dumps({"mode":"bench-done"}),flush=True)
    sys.exit(0)
if "--score-batch" in a:
    out=a[a.index("--out")+1]
    rows=[json.loads(x) for x in open(a[a.index("--score-batch")+1])]
    with open(out,"w") as f:
        for r in rows:
            f.write(json.dumps({"qid":r["qid"],"letter_logits":
                [0.0]*10})+"\\n")
    print(json.dumps({"mode":"score-batch-done"}))
    sys.exit(0)
for i,tok in enumerate([760,6511,314,9338,369,11751,13,248046]):
    print(f"gen {i} {tok}")
print("done gen=8")
"""
STUB_BENCH = """#!/usr/bin/env python3
import json
print(json.dumps([{"n_prompt":128,"avg_ts":4.0},
                  {"n_gen":32,"avg_ts":2.0}]))
"""


def dry_run(work):
    cand = os.path.join(work, "stub_candidate")
    lldir = os.path.join(work, "stub_llama")
    os.makedirs(lldir, exist_ok=True)
    open(cand, "w").write(STUB_CAND)
    open(os.path.join(lldir, "llama-bench"), "w").write(STUB_BENCH)
    os.chmod(cand, 0o755)
    os.chmod(os.path.join(lldir, "llama-bench"), 0o755)
    return cand, lldir


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models"))
    ap.add_argument("--work", default=os.path.expanduser("~/c7-work"))
    ap.add_argument("--out", default=os.path.expanduser("~/c7-3450u-log"))
    ap.add_argument("--download-model", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--mmlu", type=int, default=0,
                    help="optional letter subset N (0=off, e.g. 25)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(a.work, exist_ok=True)
    S["dry_run"] = a.dry_run
    S["config"] = {"shelf_bytes": SHELF, "rss_cap_bytes": RSS_CAP,
                   "rounds": a.rounds, "mmlu": a.mmlu,
                   "threads": [4, 1]}
    step("preflight", lambda: preflight(a.dry_run))
    step("model", lambda: model_step(a.model_dir, a.download_model,
                                     a.dry_run))
    if a.dry_run:
        cand, lldir = dry_run(a.work)
        S["steps"]["build"] = {"ok": True, "value": {"dry_run": True}}
        save()
    else:
        built = step("build", lambda: build_step(a.work, False))
        cand, lldir = built["candidate"], built["llama_dir"]
    s1 = os.path.join(a.model_dir, SHARDS[0][0])

    def plan():
        r = run([cand, s1, "1", "1", "--plan", "--shelf-bytes",
                 str(SHELF), "--rss-cap-bytes", str(RSS_CAP)], 600)
        open(os.path.join(OUT, "candidate-plan.txt"), "w").write(
            r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"--plan rc={r.returncode}: "
                               f"{(r.stdout+r.stderr)[-600:]}")
        return {"plan": r.stdout.strip().splitlines(),
                "rss_estimate_line": [x for x in r.stderr.splitlines()
                                      if "rss-estimate" in x]}
    step("plan", plan)
    paris = step("paris", lambda: paris_step(cand, s1, a.dry_run))
    if not paris["paris_exact"]:
        log("WARNING Paris gen != pod verdict; bench continues, "
            "numbers flagged suspect in summary")
        S["paris_suspect"] = True
    step("bench", lambda: bench_step(
        cand, s1, lldir, 2 if a.dry_run else a.rounds))
    if a.mmlu and not a.dry_run:
        step("mmlu", lambda: mmlu_step(cand, s1, lldir, a.work, a.mmlu))
    save()
    tar_path = OUT.rstrip("/") + ".tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(OUT, arcname=os.path.basename(OUT.rstrip("/")))
    log(f"DONE. Send back: {tar_path} (schema c7-3450u-log/1, "
        f"summary.json inside)")
    print(tar_path)


if __name__ == "__main__":
    main()
