#!/usr/bin/env python3
"""Pod-side Qwen4 FINAL session (s742): C4 candidate vs ggml,
paired bench + MMLU-Pro letter scoring. Runs ON the pod via
bench-runpod/runpod_ctl.py start --script
qwen4-final-s742/pod_final.py (workflow runpod-final.yml).

Jon cap: $1.00 total, refuse hourly >$0.70, cpu3g-16 EU-RO-1,
wrap-up $0.80/75 min (workflow cap math + this script's
--deadline-min), terminate-don't-stop, deletion verified by
workflow. Evidence checkpointed incrementally: results.json
after every step, scores.jsonl append+fsync per question.

Order (pre-registered docs/qwen4-tier-c-waves.md): download+sha
model -> build candidate+ggml -> Paris sanity candidate ->
tokenize/freeze MMLU prompts (ggml server) -> stop server ->
candidate score-batch adaptive n in {100,75,50} by first-3
projection, hard stop deadline-(ggml+bench+reserve) -> ggml
MMLU paired set -> paired speed pp128/tg32 x5 interleaved
t8+t1 + tg128 anchor r1 -> metrics/report. Squeeze order: tg128
anchor, t1 speed units, bench rounds 5->3, MMLU n 100->75->50
(paired set shrinks for both). Never squeezed: Paris sanity,
deletion verification, evidence fetch reserve.
"""
import argparse
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "qwen4-final-s742"))
import mmlu_metrics  # noqa: E402
import mmlu_subset  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "pod_paris", os.path.join(HERE, "qwen4-paris-s684",
                              "pod_paris.py"))
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

PARIS_GEN_WANT = [760, 6511, 314, 9338, 369, 11751, 13, 248046]
SHELF = int(os.environ.get("FINAL_SHELF_BYTES", str(20 * 1024**3)))
GGML_PER_Q_S = 6.0       # reserve estimate per ggml question
BENCH_RESERVE_S = 900.0  # 5 rounds t8+t1 est ~550-700s + anchor
FINAL_RESERVE_S = 600.0  # evidence fetch + delete (workflow)
OUT = "/root/out"
W = pp.W


def choose_n(per_q_s, load_s, budget_s):
    """Largest adaptive n whose projected candidate wall fits."""
    for n in (100, 75, 50):
        if load_s + per_q_s * n <= budget_s:
            return n
    return 50  # floor: hard-stop timeout still protects cap


def bench_summary(units):
    """units: [{threads, cand_pp, cand_tg32, ggml_pp, ggml_tg32}]
    -> median ratios + A/A spread (IQR/median) per thread count."""
    out = {}
    for t in sorted({u["threads"] for u in units}):
        us = [u for u in units if u["threads"] == t]
        def med(key):
            vals = [u[key] for u in us if u.get(key)]
            return statistics.median(vals) if vals else None
        def spread(key):
            vals = sorted(u[key] for u in us if u.get(key))
            if len(vals) < 4:
                return None
            q = statistics.quantiles(vals, n=4)
            return (q[2] - q[0]) / statistics.median(vals)
        cpp, gpp = med("cand_pp"), med("ggml_pp")
        ctg, gtg = med("cand_tg32"), med("ggml_tg32")
        out[str(t)] = {
            "rounds": len(us),
            "cand_pp128_tok_s_median": cpp,
            "ggml_pp128_tok_s_median": gpp,
            "pp_ratio_cand_ggml": cpp / gpp if cpp and gpp else None,
            "cand_tg32_tok_s_median": ctg,
            "ggml_tg32_tok_s_median": gtg,
            "tg32_ratio_cand_ggml": ctg / gtg if ctg and gtg else None,
            "cand_pp_aa_iqr_over_median": spread("cand_pp"),
            "ggml_pp_aa_iqr_over_median": spread("ggml_pp"),
            "cand_tg32_aa_iqr_over_median": spread("cand_tg32"),
            "ggml_tg32_aa_iqr_over_median": spread("ggml_tg32"),
        }
    return out


def paris_sanity(cand, s1):
    csv = ",".join(str(i) for i in pp.PROMPT_IDS)
    pin, cores = pp.pin_prefix(8)
    cmd = pin + [cand, s1, csv, "8", "--prefill", "--threads", "8",
                 "--shelf-bytes", str(SHELF)]
    t0 = time.time()
    r = pp.run(cmd, pp.left(300))
    open(os.path.join(OUT, "candidate-paris.stderr.log"),
         "w").write(r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"candidate Paris rc={r.returncode}: "
                           f"{r.stderr[-600:]}")
    gen = [int(x.split()[2]) for x in r.stdout.splitlines()
           if x.startswith("gen ")]
    return {"gen_ids": gen, "want": PARIS_GEN_WANT,
            "paris_exact": gen == PARIS_GEN_WANT,
            "wall_s": round(time.time() - t0, 1),
            "pinned_cores": cores, "threads": 8}


class Server:
    def __init__(self, lldir, s1, port=18299):
        self.port = port
        self.logf = open(os.path.join(OUT, "ggml-server.log"), "a")
        self.proc = subprocess.Popen(
            [os.path.join(lldir, "llama-server"), "-m", s1,
             "-c", "1024", "-t", "8", "-ngl", "0", "--offline",
             "--no-warmup", "--reasoning", "off", "--no-repack",
             "-lm", "mmap", "-lzm", "on", "--fit", "off",
             "--host", "127.0.0.1", "--port", str(port)],
            stdout=self.logf, stderr=subprocess.STDOUT)
        self.url = f"http://127.0.0.1:{port}"
        t0 = time.time()
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(
                        self.url + "/health", timeout=5) as resp:
                    if json.load(resp).get("status") == "ok":
                        break
            except Exception:
                pass
            if time.time() - t0 > min(600, pp.left(600)):
                raise RuntimeError("llama-server /health timeout")
            time.sleep(2)
        self.load_s = round(time.time() - t0, 1)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.logf.close()


def freeze_mmlu(lldir, s1):
    ds = mmlu_subset.DATASET
    url = (f"https://huggingface.co/datasets/{ds['repo']}/resolve/"
           f"{ds['rev']}/{ds['file']}")
    parquet = pp.fetch(url, os.path.join(W, "mmlu-pro-test.parquet"),
                       ds["sha256"])
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        r = pp.run([sys.executable, "-m", "pip", "install",
                    "--quiet", "pyarrow"], pp.left(600))
        if r.returncode != 0:
            raise RuntimeError(f"pip pyarrow: {r.stderr[-400:]}")
    srv = Server(lldir, s1)
    try:
        r = pp.run([sys.executable,
                    os.path.join(HERE, "qwen4-final-s742",
                                 "mmlu_subset.py"),
                    "--parquet", parquet, "--server", srv.url,
                    "--out", os.path.join(OUT, "prompts.jsonl"),
                    "--meta", os.path.join(OUT, "subset.json")],
                   pp.left(900))
        if r.returncode != 0:
            raise RuntimeError(f"mmlu_subset: {r.stderr[-800:]}")
        return {"server_load_s": srv.load_s,
                "subset_stdout": r.stdout.strip()}
    finally:
        srv.stop()


def run_score(cand, s1, prompts_path, scores_path, resume,
              timeout_s):
    pin, cores = pp.pin_prefix(8)
    cmd = pin + [cand, s1, "--score-batch", prompts_path,
                 "--out", scores_path, "--threads", "8",
                 "--shelf-bytes", str(SHELF), "--heartbeat"]
    if resume:
        cmd.append("--resume")
    errf = open(os.path.join(OUT, "candidate-score.stderr.log"), "a")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=errf, text=True, bufsize=1)
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line.strip())
            pp.log(f"score: {line.strip()[:160]}")
            if time.time() - t0 > timeout_s:
                proc.kill()
                raise TimeoutError(
                    f"score-batch hard stop at {timeout_s:.0f}s")
        rc = proc.wait(timeout=60)
    finally:
        errf.close()
    if rc != 0:
        raise RuntimeError(f"score-batch rc={rc}")
    return {"wall_s": round(time.time() - t0, 1), "lines": lines,
            "pinned_cores": cores}


def candidate_mmlu(cand, s1):
    prompts = [json.loads(x) for x in
               open(os.path.join(OUT, "prompts.jsonl"))]
    scores = os.path.join(OUT, "scores.jsonl")
    # First-3 projection (also the first 3 scored rows, resumed).
    p3 = os.path.join(W, "prompts_3.jsonl")
    with open(p3, "w") as f:
        for r in prompts[:3]:
            f.write(json.dumps(r) + "\n")
    reserve = BENCH_RESERVE_S + FINAL_RESERVE_S
    first = run_score(cand, s1, p3, scores, resume=False,
                      timeout_s=max(120, pp.left(reserve + 600)))
    done = [json.loads(x) for x in open(scores)]
    per_q = statistics.median(r["wall_s"] for r in done)
    load_s = 0.0
    for line in first["lines"]:
        try:
            load_s = json.loads(line).get("load_wall_s", load_s)
        except Exception:
            pass
    budget = pp.left(reserve) - GGML_PER_Q_S * 100
    n = choose_n(per_q, load_s, budget)
    pp.log(f"adaptive n={n} per_q={per_q:.1f}s load={load_s:.1f}s "
           f"budget={budget:.0f}s")
    pn = os.path.join(W, f"prompts_{n}.jsonl")
    with open(pn, "w") as f:
        for r in prompts[:n]:
            f.write(json.dumps(r) + "\n")
    hard = max(60, pp.left(reserve + GGML_PER_Q_S * n))
    timed_out = False
    try:
        rest = run_score(cand, s1, pn, scores, resume=True,
                         timeout_s=hard)
    except TimeoutError as e:
        timed_out = True
        rest = {"error": str(e)}
        pp.log(f"score hard stop: {e}; partial scores kept")
    done = [json.loads(x) for x in open(scores)]
    return {"adaptive_n": n, "per_q_median_s": per_q,
            "load_wall_s": load_s, "budget_s": round(budget),
            "first3": first, "rest": rest,
            "hard_stop_timeout": timed_out,
            "n_scored": len(done),
            "qids": [r["qid"] for r in done]}


def ggml_mmlu(lldir, s1, qids):
    prompts = {json.loads(x)["qid"]: json.loads(x) for x in
               open(os.path.join(OUT, "prompts.jsonl"))}
    out_path = os.path.join(OUT, "ggml_scores.jsonl")
    srv = Server(lldir, s1)
    rows = []
    try:
        with open(out_path, "w") as out:
            for qid in qids:
                if pp.left(BENCH_RESERVE_S + FINAL_RESERVE_S) < 60:
                    pp.log("ggml MMLU squeeze: deadline, stopping")
                    break
                ids = prompts[qid]["ids"]
                row = None
                for n_probs in (2048, 248320):
                    comp = pp.http_json(srv.port, "/completion", {
                        "prompt": ids, "n_predict": 1,
                        "n_probs": n_probs, "temperature": 0,
                        "cache_prompt": True}, 180)
                    probs = comp.get("completion_probabilities") or []
                    top = {e["id"]: e["logprob"] for e in
                           (probs[0].get("top_logprobs") or [])} \
                        if probs else {}
                    if all(l in top
                           for l in mmlu_subset.LETTER_IDS):
                        row = {"qid": qid,
                               "letter_ids": mmlu_subset.LETTER_IDS,
                               "letter_logits": [
                                   top[l] for l in
                                   mmlu_subset.LETTER_IDS],
                               "n_probs_used": n_probs,
                               "timings": comp.get("timings")}
                        break
                if row is None:
                    raise RuntimeError(
                        f"ggml letter missing for {qid} even at "
                        f"n_probs=248320")
                out.write(json.dumps(row) + "\n")
                out.flush()
                os.fsync(out.fileno())
                rows.append(row)
    finally:
        srv.stop()
    return {"server_load_s": srv.load_s, "n_scored": len(rows),
            "qids": [r["qid"] for r in rows]}


def ggml_bench_unit(lldir, s1, threads, tg):
    pin, cores = pp.pin_prefix(threads)
    r = pp.run(pin + [os.path.join(lldir, "llama-bench"), "-m", s1,
                      "-p", "128", "-n", str(tg), "-r", "1",
                      "-t", str(threads), "-ngl", "0",
                      "--no-warmup", "--repack", "0", "-lm", "mmap",
                      "-lzm", "on", "-o", "json"],
               max(60, pp.left(FINAL_RESERVE_S)))
    if r.returncode != 0:
        raise RuntimeError(f"llama-bench t{threads}: "
                           f"{r.stderr[-400:]}")
    pp_ts = tg_ts = None
    for x in json.loads(r.stdout):
        if x.get("n_prompt") == 128:
            pp_ts = x.get("avg_ts")
        if x.get("n_gen") == tg:
            tg_ts = x.get("avg_ts")
    return {"pp128_tok_s": pp_ts, f"tg{tg}_tok_s": tg_ts,
            "pinned_cores": cores}


def paired_bench(cand, s1, lldir):
    prompts = [json.loads(x) for x in
               open(os.path.join(OUT, "prompts.jsonl"))]
    bench_prompt = ",".join(str(i) for i in prompts[0]["ids"])
    pin, cores = pp.pin_prefix(8)
    cmd = pin + [cand, s1, bench_prompt, "--bench",
                 "--bench-rounds", "5", "--bench-threads", "8,1",
                 "--bench-stdin", "--shelf-bytes", str(SHELF)]
    errf = open(os.path.join(OUT, "candidate-bench.stderr.log"), "w")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=errf,
                            text=True, bufsize=1)
    units, skipped = [], []
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            ev = json.loads(line)
            if ev["mode"] == "bench-start":
                pp.R["bench_candidate_start"] = ev
                pp.save()
                continue
            if ev["mode"] == "bench-done":
                break
            if ev["mode"] != "bench-ready":
                continue
            rnd, t = ev["round"], ev["threads"]
            # Squeeze order: t1 units first, then rounds >3.
            if (t == 1 and pp.left(FINAL_RESERVE_S) < 1200) or \
                    (rnd > 3 and pp.left(FINAL_RESERVE_S) < 900):
                skipped.append({"round": rnd, "threads": t,
                                "reason": "deadline squeeze"})
                proc.kill()
                break
            tg = 128 if rnd == 1 else 32
            unit = {"round": rnd, "threads": t}
            def cand_unit():
                proc.stdin.write("go\n")
                proc.stdin.flush()
                while True:
                    ln = proc.stdout.readline()
                    if not ln:
                        raise RuntimeError("candidate bench EOF")
                    r = json.loads(ln)
                    if r["mode"] == "bench-round":
                        return r
            if rnd % 2 == 1:  # alternate order vs drift
                g = ggml_bench_unit(lldir, s1, t, tg)
                c = cand_unit()
            else:
                c = cand_unit()
                g = ggml_bench_unit(lldir, s1, t, tg)
            unit.update({
                "cand_pp": c["pp128_tok_s"],
                "cand_tg32": c["tg32_tok_s"],
                "cand_tg128": c["tg128_tok_s"],
                "ggml_pp": g["pp128_tok_s"],
                "ggml_tg32": g.get("tg32_tok_s"),
                "ggml_tg128": g.get("tg128_tok_s"),
                "cand_round": c, "ggml_unit": g})
            units.append(unit)
            pp.R["bench_units"] = units
            pp.save()
            pp.log(f"bench r{rnd} t{t}: cand pp={unit['cand_pp']} "
                   f"tg32={unit['cand_tg32']} ggml pp="
                   f"{unit['ggml_pp']} tg32={unit['ggml_tg32']}")
    finally:
        if proc.poll() is None:
            proc.kill()
        errf.close()
    return {"units": units, "skipped": skipped,
            "summary": bench_summary(units), "pinned_cores": cores}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/out")
    ap.add_argument("--deadline-min", type=float, default=58)
    ap.add_argument("--label", default="runpod-final")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(W, exist_ok=True)
    pp.OUT = OUT
    pp.T0 = time.time()
    pp.DEADLINE = pp.T0 + a.deadline_min * 60
    pp.R = {"label": a.label, "steps": {},
            "cap": {"total_usd": 1.00, "refuse_hourly_over": 0.70,
                    "wrap_up": "$0.80/75min",
                    "deadline_min": a.deadline_min}}
    pp.step("machine", pp.machine)
    s1 = pp.step("download_sha", pp.download_shards, fatal=True)
    cand = pp.step("build_candidate", pp.build_candidate, fatal=True)
    lldir = pp.step("llama_fetch", pp.llama_dir, fatal=True)
    pp.step("candidate_plan", lambda: pp.candidate_plan(cand, s1))
    paris = pp.step("paris_sanity", lambda: paris_sanity(cand, s1))
    if paris and not paris["paris_exact"]:
        pp.R["paris_suspect"] = True
        pp.log("WARNING Paris gen != session-2 exact; eval/bench "
               "numbers suspect, continuing per pre-registration")
    frozen = pp.step("mmlu_freeze", lambda: freeze_mmlu(lldir, s1))
    cand_mmlu = None
    if frozen:
        cand_mmlu = pp.step("candidate_mmlu",
                            lambda: candidate_mmlu(cand, s1))
    ggml_m = None
    if cand_mmlu and cand_mmlu["n_scored"]:
        ggml_m = pp.step("ggml_mmlu", lambda: ggml_mmlu(
            lldir, s1, cand_mmlu["qids"]))
    if cand_mmlu and ggml_m and ggml_m["n_scored"]:
        def do_metrics():
            m = mmlu_metrics.metrics(
                mmlu_metrics.load_jsonl(
                    os.path.join(OUT, "prompts.jsonl")),
                mmlu_metrics.load_jsonl(
                    os.path.join(OUT, "scores.jsonl")),
                mmlu_metrics.load_jsonl(
                    os.path.join(OUT, "ggml_scores.jsonl")))
            with open(os.path.join(OUT, "metrics.json"), "w") as f:
                json.dump(m, f, indent=1)
            return m
        pp.step("mmlu_metrics", do_metrics)
    if frozen:
        pp.step("paired_bench",
                lambda: paired_bench(cand, s1, lldir))
    pp.step("machine_end", pp.machine)
    pp.save()
    ok = all(pp.R["steps"].get(k, {}).get("ok") for k in
             ("download_sha", "paris_sanity"))
    pp.log(f"done ok={ok} elapsed={time.time() - pp.T0:.0f}s")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
