#!/usr/bin/env python3
"""Pod-side Qwen4 real-35B Paris sequence (s684/s729, RunPod session).

Runs ON the pod, started detached by bench-runpod/runpod_ctl.py start
--script qwen4-paris-s684/pod_paris.py. Jon cap 2026-12-31: $1.50 /
120 min pod lifetime for this session only; the workflow enforces
hourly x minutes, this script enforces its own --deadline-min wall
budget and checkpoints results.json after every step so a cap-kill
loses nothing already proven.

Order (Paris verdicts before bench): host label -> shard download
(parallel) + sha256 -> compiler/llama fetch + candidate build ->
candidate --plan -> ggml server Paris (apply-template, tokenize,
/completion full logprobs) -> candidate Paris (shelf resident,
streaming vals parse: top-20 + logsumexp kept, full logits only
for gen positions, for KL) -> logits/KL vs ggml -> llama-bench
pp128/tg128 t1,t8 r1 if time remains.

Env overrides for local synthetic testing: PARIS_MODEL_S1 (skip
download, use this gguf), PARIS_LLAMA_DIR (dir with llama-server
etc), PARIS_CANDIDATE (prebuilt engine_qwen4), PARIS_GEN,
PARIS_SHELF_BYTES, PARIS_SKIP_BENCH=1.
"""
import argparse
import json
import math
import os
import re
import resource
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.environ.get("PARIS_WORK", "/root/w")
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
# Same pins as bench-runpod/pod_bench.py (compiler + ggml b13368).
RELEASE = ("https://github.com/jon44ai-svg/llm.rattle/releases/download/"
           "rattle-compiler-qwen3-2026-12-27")
COMPILER_ZIP = ("rattle-01736db1.zip",
                "35d46ee28d5b50cce5ce7da4093710fa90a73f38b44efecd3ecfe10b1718f6c4")
COMPILER_BIN_SHA = "42eebc1404734ae66549a4876db684bc986e8d9477edba310efeea11983106bf"
LLAMA_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/b13368/"
             "llama-b13368-bin-ubuntu-x64.tar.gz")
LLAMA_SHA = "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"
OPENRATTLE_TARBALL = ("https://codeload.github.com/openrattleorg/rattle/tar.gz/"
                      "01736db1beb1a38876fbae7bb98eecb1c5528c08")
OPENRATTLE_TARBALL_SHA = "7cba1e9e8121f85feb6b2da1cea56882219089c479bb2c6ac2a78764e1cb67fe"  # measured 2027-01-01; fetch-by-SHA prompts for auth (s743)
OPENRATTLE_COMMIT = "01736db1beb1a38876fbae7bb98eecb1c5528c08"
PLAN_WANT = {"resident": (759, 2166493696), "shelf": (120, 18119393280),
             "gather": (2, 12060602368), "stream": (1, 540344320)}
PROMPT = "What is the capital of France?"
# Session-1 ggml /apply-template+/tokenize output (run 52967949640),
# so candidate Paris runs before ggml in session 2; ggml re-run
# must reproduce these ids exactly or KL is not comparable.
PROMPT_IDS = [248045, 8678, 198, 24342, 286, 4879, 369, 716, 310,
              974, 13, 248046, 198, 248045, 846, 198, 3710, 369,
              279, 6511, 314, 9338, 30, 248046, 198, 248045,
              74455, 198, 248068, 248069]

T0 = time.time()
DEADLINE = None
OUT = "/root/out"
R = {"steps": {}}


def log(msg):
    print(f"[pod_paris +{time.time()-T0:7.1f}s] {msg}", flush=True)


def left(reserve=0):
    return DEADLINE - time.time() - reserve


def save():
    R["elapsed_s"] = round(time.time() - T0, 1)
    tmp = os.path.join(OUT, "results.json.tmp")
    with open(tmp, "w") as f:
        json.dump(R, f, indent=1, default=str)
    os.replace(tmp, os.path.join(OUT, "results.json"))


def step(name, fn, fatal=False):
    t0 = time.time()
    try:
        val = fn()
        R["steps"][name] = {"ok": True, "wall_s": round(time.time() - t0, 1),
                            "value": val}
        log(f"{name}: ok in {time.time()-t0:.1f}s")
    except Exception as e:  # recorded, sequence continues unless fatal
        R["steps"][name] = {"ok": False, "wall_s": round(time.time() - t0, 1),
                            "error": f"{type(e).__name__}: {e}"[:2000]}
        log(f"{name}: FAILED {e}")
        save()
        if fatal:
            raise
    save()
    return R["steps"][name].get("value")


def run(cmd, timeout, **kw):
    return subprocess.run(cmd, capture_output=True, text=True,
                          timeout=max(10, timeout), **kw)


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def fetch(url, dest, want):
    if os.path.exists(dest) and sha256(dest) == want:
        return dest
    r = run(["curl", "-fsSL", "--retry", "3", "-o", dest, url], left(120))
    if r.returncode != 0:
        raise RuntimeError(f"download {url}: {r.stderr[-400:]}")
    got = sha256(dest)
    if got != want:
        raise RuntimeError(f"sha256 {os.path.basename(dest)} {got} != {want}")
    return dest


def machine():
    cpuinfo = open("/proc/cpuinfo").read()
    model = re.search(r"model name\s*:\s*(.*)", cpuinfo)
    flags = cpuinfo.split("flags", 1)[-1].split("\n", 1)[0].split()
    mem = dict(re.findall(r"^(\w+):\s+(\d+)", open("/proc/meminfo").read(), re.M))
    return {"cpu_model": model.group(1) if model else None,
            "avx512f": "avx512f" in flags,
            "avx_vnni": "avx_vnni" in flags,
            "avx512_vnni": "avx512_vnni" in flags,
            "simd_flags": sorted(f for f in flags
                                 if f.startswith(("avx", "amx", "fma"))),
            "cpuset": sorted(os.sched_getaffinity(0)),
            "mem_total_kb": int(mem.get("MemTotal", 0)),
            "mem_available_kb": int(mem.get("MemAvailable", 0)),
            "loadavg": open("/proc/loadavg").read().strip(),
            "kernel": os.uname().release,
            "disk_free_gb": round(os.statvfs(W).f_bavail *
                                  os.statvfs(W).f_frsize / 1e9, 1)}


def download_shards():
    if os.environ.get("PARIS_MODEL_S1"):
        return os.environ["PARIS_MODEL_S1"]
    procs = []
    for name, size, want in SHARDS:
        dest = os.path.join(W, name)
        if os.path.exists(dest) and os.path.getsize(dest) == size:
            continue
        procs.append((name, subprocess.Popen(
            ["curl", "-fsSL", "--retry", "3", "-o", dest + ".part", HF + name],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)))
    for name, p in procs:
        _, err = p.communicate(timeout=max(60, left(600)))
        if p.returncode != 0:
            raise RuntimeError(f"download {name}: {err[-400:]}")
        os.replace(os.path.join(W, name + ".part"), os.path.join(W, name))
        log(f"downloaded {name}")
    out = {}
    for name, size, want in SHARDS:
        dest = os.path.join(W, name)
        got_size = os.path.getsize(dest)
        got = sha256(dest)
        out[name] = {"size": got_size, "sha256": got,
                     "size_ok": got_size == size, "sha_ok": got == want}
        if got_size != size or got != want:
            raise RuntimeError(f"verify {name}: size {got_size} sha {got}")
        log(f"sha256 ok {name}")
    R["shards"] = out
    return os.path.join(W, SHARDS[0][0])


def build_candidate():
    if os.environ.get("PARIS_CANDIDATE"):
        return os.environ["PARIS_CANDIDATE"]
    import zipfile
    zp = fetch(f"{RELEASE}/{COMPILER_ZIP[0]}", f"{W}/{COMPILER_ZIP[0]}",
               COMPILER_ZIP[1])
    with zipfile.ZipFile(zp) as z:
        if z.namelist() != ["rattle"]:
            raise RuntimeError(f"compiler zip contents {z.namelist()}")
        z.extract("rattle", W)
    if sha256(f"{W}/rattle") != COMPILER_BIN_SHA:
        raise RuntimeError("compiler binary sha256 mismatch")
    os.chmod(f"{W}/rattle", 0o755)
    orr = f"{W}/openrattle"
    if not os.path.exists(f"{orr}/.pin-{OPENRATTLE_COMMIT}"):
        tgz = fetch(OPENRATTLE_TARBALL, f"{W}/openrattle.tar.gz",
                    OPENRATTLE_TARBALL_SHA)
        os.makedirs(orr, exist_ok=True)
        r = run(["tar", "xzf", tgz, "-C", orr, "--strip-components=1"],
                left(300))
        if r.returncode != 0:
            raise RuntimeError(f"openrattle tar: {r.stderr[-300:]}")
        open(f"{orr}/.pin-{OPENRATTLE_COMMIT}", "w").write(OPENRATTLE_COMMIT)
    if not os.path.isdir(f"{orr}/rattle"):
        raise RuntimeError("openrattle tarball missing rattle/ stdlib root")
    root = f"{orr}/rattle"
    os.makedirs(f"{root}/build", exist_ok=True)
    run(["cp", f"{W}/rattle", f"{root}/build/rattle"], 30)
    env = dict(os.environ, OPENRATTLE_ROOT=root)
    r = run(["bash", os.path.join(HERE, "engine-qwen4", "build.sh")],
            left(300), env=env)
    open(os.path.join(OUT, "candidate-build.log"), "w").write(
        r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"candidate build rc={r.returncode}: "
                           f"{(r.stdout + r.stderr)[-600:]}")
    return os.path.join(HERE, "engine-qwen4", "engine_qwen4")


def llama_dir():
    if os.environ.get("PARIS_LLAMA_DIR"):
        return os.environ["PARIS_LLAMA_DIR"]
    tgz = fetch(LLAMA_URL, f"{W}/llama-b13368.tar.gz", LLAMA_SHA)
    r = run(["tar", "xzf", tgz, "-C", W], left(120))
    if r.returncode != 0:
        raise RuntimeError(f"llama tar: {r.stderr[-300:]}")
    found = run(["find", W, "-name", "llama-server", "-type", "f"],
                30).stdout.split()
    if not found:
        raise RuntimeError("llama-server not in b13368 tarball")
    return os.path.dirname(found[0])


def candidate_plan(cand, s1):
    r = run([cand, s1, "1", "1", "--plan"], left(120))
    txt = r.stdout + r.stderr
    open(os.path.join(OUT, "candidate-plan.txt"), "w").write(txt)
    if r.returncode != 0:
        raise RuntimeError(f"--plan rc={r.returncode}: {txt[-600:]}")
    got = {}
    for cls in PLAN_WANT:
        m = re.search(rf"plan {cls} tensors=(\d+) bytes=(\d+)", txt)
        if m:
            got[cls] = [int(m.group(1)), int(m.group(2))]
    return {"plan_text_tail": txt[-1500:], "parsed": got,
            "want": {k: list(v) for k, v in PLAN_WANT.items()},
            "exact": got == {k: list(v) for k, v in PLAN_WANT.items()}}


def http_json(port, path, body, timeout):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(),
        {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=max(10, timeout)) as resp:
        return json.load(resp)


def ggml_paris(lldir, s1, gen):
    port = 18299
    logf = open(os.path.join(OUT, "ggml-server.log"), "w")
    srv = subprocess.Popen(
        [os.path.join(lldir, "llama-server"), "-m", s1, "-c", "512",
         "-t", "8", "-ngl", "0", "--offline", "--no-warmup", "--reasoning",
         "off", "--no-repack",
         "-lm", "mmap", "-lzm", "on", "--fit", "off",
         "--host", "127.0.0.1", "--port", str(port)],
        stdout=logf, stderr=subprocess.STDOUT)
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise RuntimeError(f"llama-server exited rc={srv.returncode}")
            try:
                h = http_json(port, "/health", {}, 5) \
                    if False else json.load(urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=5))
                if h.get("status") == "ok":
                    break
            except Exception:
                pass
            if time.time() - t0 > min(600, left(600)):
                raise RuntimeError("llama-server /health timeout")
            time.sleep(2)
        load_s = time.time() - t0
        tpl = http_json(port, "/apply-template",
                        {"messages": [{"role": "user", "content": PROMPT}],
                         "chat_template_kwargs": {"enable_thinking": False}},
                        60)
        rendered = tpl["prompt"]
        tok = http_json(port, "/tokenize", {"content": rendered}, 60)
        ids = tok["tokens"]
        if ids and isinstance(ids[0], dict):
            ids = [t["id"] for t in ids]
        t1 = time.time()
        comp = http_json(port, "/completion",
                         {"prompt": ids, "n_predict": gen, "n_probs": 248320,
                          "temperature": 0, "cache_prompt": False,
                          "return_tokens": True},
                         left(900))
        gen_s = time.time() - t1
        probs = comp.get("completion_probabilities") or []
        # Keep full logprobs on disk (pod-local), summary in results.
        with open(os.path.join(W, "ggml-logprobs.json"), "w") as f:
            json.dump(probs, f)
        detok = http_json(port, "/detokenize",
                          {"tokens": comp.get("tokens") or []}, 60)
        return {"load_s": round(load_s, 1), "gen_wall_s": round(gen_s, 1),
                "rendered_prompt": rendered, "prompt_ids": ids,
                "gen_ids": comp.get("tokens"),
                "gen_text": comp.get("content"),
                "detokenized": detok.get("content"),
                "paris": "paris" in (comp.get("content") or "").lower(),
                "n_prob_positions": len(probs),
                "top_per_pos": [len(p.get("top_logprobs") or [])
                                for p in probs],
                "timings": comp.get("timings")}
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=30)
        except subprocess.TimeoutExpired:
            srv.kill()


def pin_prefix(ncores):
    # Topology-aware: pin only to cores inside this process cpuset
    # (session-1 bench died on taskset -c 0 outside the pod cpuset).
    cores = sorted(os.sched_getaffinity(0))[:ncores]
    if cores and os.path.exists("/usr/bin/taskset"):
        return ["taskset", "-c", ",".join(str(c) for c in cores)], cores
    return [], cores


def candidate_paris(cand, s1, prompt_ids, gen, shelf_bytes):
    csv = ",".join(str(i) for i in prompt_ids)
    pin, cores = pin_prefix(1)
    cmd = pin + [cand, s1, csv, str(gen), "--prefill", "--heartbeat",
                 "--shelf-bytes", str(shelf_bytes)]
    log(f"candidate: {' '.join(cmd[:4])} gen={gen} shelf={shelf_bytes}")
    errf = open(os.path.join(OUT, "candidate-paris.stderr.log"), "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=errf,
                            text=True, bufsize=1)
    steps, gen_ids, config, checksum = [], [], None, None
    cur_pos, cur = None, None  # full logits for current position
    gen_start_pos = len(prompt_ids) - 1
    kept = {}  # pos -> full logits list, gen positions only
    deadline = time.time() + max(60, left(420))
    for line in proc.stdout:
        if time.time() > deadline:
            proc.kill()
            raise RuntimeError(f"candidate exceeded budget at pos {cur_pos}")
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "config":
            config = line.strip()
        elif parts[0] == "step":
            if cur is not None and cur_pos >= gen_start_pos:
                kept[cur_pos] = cur
            cur_pos, cur = int(parts[1]), []
            steps.append({"pos": int(parts[1]), "tok": int(parts[2]),
                          "argmax": int(parts[3]),
                          "top1": float(parts[4]), "top2": float(parts[5]),
                          "t_s": round(time.time() - t0, 2)})
            if len(steps) % 8 == 0:
                log(f"candidate step pos={cur_pos} argmax={parts[3]} "
                    f"elapsed={time.time()-t0:.0f}s")
        elif parts[0] == "vals" and cur is not None:
            cur.append(float(parts[4]))
        elif parts[0] == "gen":
            gen_ids.append(int(parts[2]))
        elif parts[0] == "checksum":
            checksum = float(parts[1])
    if cur is not None and cur_pos >= gen_start_pos:
        kept[cur_pos] = cur
    rc = proc.wait(timeout=60)
    errf.close()
    wall = time.time() - t0
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    err = open(os.path.join(OUT, "candidate-paris.stderr.log")).read()
    shelf = re.findall(r"shelf cap_bytes=.*", err)
    with open(os.path.join(W, "candidate-logits.json"), "w") as f:
        json.dump({str(k): v for k, v in kept.items()}, f)
    if rc != 0:
        raise RuntimeError(f"candidate rc={rc}: {err[-800:]}")
    return {"wall_s": round(wall, 1), "pinned_cores": cores,
            "config": config, "steps": steps,
            "gen_ids": gen_ids, "checksum": checksum,
            "child_maxrss_kb": rss_kb,
            "shelf_final": shelf[-1] if shelf else None,
            "heartbeat_tail": err.splitlines()[-5:]}


def logits_kl(prompt_len, ggml_gen, cand_gen):
    probs = json.load(open(os.path.join(W, "ggml-logprobs.json")))
    cand = {int(k): v for k, v in
            json.load(open(os.path.join(W, "candidate-logits.json"))).items()}
    rows = []
    for i in range(min(len(probs), len(ggml_gen))):
        pos = prompt_len - 1 + i
        if pos not in cand:
            break
        # Comparable only while candidate greedy == ggml greedy so far.
        if cand_gen[:i] != ggml_gen[:i]:
            break
        g = {e["id"]: e["logprob"] for e in probs[i]["top_logprobs"]}
        logits = cand[pos]
        mx = max(logits)
        lse = mx + math.log(sum(math.exp(x - mx) for x in logits))
        kl_g_c = kl_c_g = 0.0
        max_d = 0.0
        for tid, glp in g.items():
            clp = logits[tid] - lse
            kl_g_c += math.exp(glp) * (glp - clp)
            kl_c_g += math.exp(clp) * (clp - glp)
            max_d = max(max_d, abs(glp - clp))
        g_top = sorted(g, key=g.get, reverse=True)[:20]
        c_top = sorted(range(len(logits)), key=logits.__getitem__,
                       reverse=True)[:20]
        rows.append({"i": i, "pos": pos, "ggml_tok": ggml_gen[i],
                     "kl_ggml_cand": kl_g_c, "kl_cand_ggml": kl_c_g,
                     "max_abs_dlogprob": max_d,
                     "argmax_ggml": g_top[0], "argmax_cand": c_top[0],
                     "argmax_agree": g_top[0] == c_top[0],
                     "top20_overlap": len(set(g_top) & set(c_top)),
                     "n_ggml_probs": len(g), "vocab_cand": len(logits)})
    if not rows:
        raise RuntimeError("no comparable positions")
    return {"positions": rows,
            "mean_kl_ggml_cand": sum(r["kl_ggml_cand"] for r in rows) / len(rows),
            "mean_kl_cand_ggml": sum(r["kl_cand_ggml"] for r in rows) / len(rows),
            "max_abs_dlogprob": max(r["max_abs_dlogprob"] for r in rows),
            "argmax_agree": f"{sum(r['argmax_agree'] for r in rows)}/{len(rows)}",
            "comparable_positions": len(rows)}


def bench(lldir, s1):
    if left(240) < 120:
        raise RuntimeError(f"only {left(240):.0f}s left, bench skipped")
    out = []
    for threads in (1, 8):
        if left(180) < 90:
            out.append({"n_threads": threads, "skipped": "deadline"})
            continue
        pin, cores = pin_prefix(threads)
        r = run(pin + [os.path.join(lldir, "llama-bench"),
                       "-m", s1, "-p", "128", "-n", "128", "-r", "1",
                       "-t", str(threads), "-ngl", "0", "--no-warmup",
                       "--repack", "0", "-lm", "mmap", "-lzm", "on",
                       "-o", "json"], left(180))
        with open(os.path.join(OUT, "ggml-bench.log"), "a") as f:
            f.write(f"--- t{threads} pin={cores}\n{r.stderr}")
        if r.returncode != 0:
            out.append({"n_threads": threads, "pinned_cores": cores,
                        "error": r.stderr[-400:]})
            continue
        for x in json.loads(r.stdout):
            out.append({"n_prompt": x.get("n_prompt"),
                        "n_gen": x.get("n_gen"),
                        "n_threads": x.get("n_threads"),
                        "pinned_cores": cores,
                        "avg_ts": x.get("avg_ts"),
                        "stddev_ts": x.get("stddev_ts"),
                        "model_type": x.get("model_type"),
                        "cpu_info": x.get("cpu_info")})
    if not any("avg_ts" in o for o in out):
        raise RuntimeError(f"llama-bench all failed: {out}")
    return out


def main():
    global DEADLINE, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/out")
    ap.add_argument("--deadline-min", type=float, default=100)
    ap.add_argument("--label", default="runpod-paris")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(W, exist_ok=True)
    DEADLINE = T0 + a.deadline_min * 60
    gen = int(os.environ.get("PARIS_GEN", "16"))
    shelf = int(os.environ.get("PARIS_SHELF_BYTES", str(20 * 1024**3)))
    R["label"] = a.label
    R["gen"] = gen
    R["deadline_min"] = a.deadline_min
    step("machine", machine)
    # Build/fetch while shards download would need threads; download
    # first (dominant), it is parallel across shards.
    s1 = step("download_sha", download_shards, fatal=True)
    cand = step("build_candidate", build_candidate, fatal=True)
    lldir = step("llama_fetch", llama_dir, fatal=True)
    step("candidate_plan", lambda: candidate_plan(cand, s1))
    # Session 2 priority: candidate verdict first (prompt ids from
    # session 1), ggml re-run after for same-session logits/KL.
    cp = step("candidate_paris", lambda: candidate_paris(
        cand, s1, PROMPT_IDS, gen, shelf))
    if cp:
        step("candidate_detok", lambda: detok(lldir, s1, cp["gen_ids"]))
    gg = step("ggml_paris", lambda: ggml_paris(lldir, s1, gen))
    if gg and gg["prompt_ids"] != PROMPT_IDS:
        R["prompt_ids_mismatch"] = gg["prompt_ids"]
        log("WARNING ggml prompt_ids differ from session-1 ids; "
            "KL not comparable")
        gg = None
    if cp and gg:
        step("logits_kl", lambda: logits_kl(
            len(PROMPT_IDS), gg["gen_ids"], cp["gen_ids"]))
    if os.environ.get("PARIS_SKIP_BENCH") != "1":
        step("ggml_bench", lambda: bench(lldir, s1))
    step("machine_end", machine)
    save()
    ok = all(R["steps"].get(k, {}).get("ok") for k in
             ("download_sha", "ggml_paris", "candidate_paris"))
    log(f"done ok={ok} elapsed={time.time()-T0:.0f}s")
    return 0 if ok else 4


def detok(lldir, s1, ids):
    r = run([os.path.join(lldir, "llama-tokenize"), "-m", s1,
             "--ids", ",".join(str(i) for i in ids)], 300)
    return {"rc": r.returncode, "stdout": r.stdout.strip(),
            "stderr_tail": r.stderr[-300:]}


if __name__ == "__main__":
    sys.exit(main())
