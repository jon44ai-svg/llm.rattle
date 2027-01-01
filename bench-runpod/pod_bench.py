#!/usr/bin/env python3
"""Pod-side bench for .github/workflows/runpod-bench.yml (stdlib only).

Runs inside a Runpod CPU pod (image runpod/base:3.1.1-ubuntu2404), from a
shallow checkout of the commit that triggered the workflow. It does the
whole 2026-12-27 probe procedure end to end, unattended:

  1. machine report (CPU model, flags, cgroup quota, cpuset, SMT siblings)
  2. download + sha256-verify the compiler zip and model (llm.rattle
     release) and the llama.cpp b13368 prebuilt (ggml-org release)
  3. fetch Open Rattle at the pinned commit, build shipped engine-v20-residue (build.py, foreign VNNI TUs)
  4. Paris QA gate
  5. optional preflight A/A (ggml vs ggml at the highest thread count):
     a noisy host is caught before the long bench is paid for
  6. the bench itself: the t1 quotable section runs through
     bench/harness/harness.py with the committed bench-runpod/manifest.json
     (Phase 3, s713; bench-result/1 written to bench-result.json, raw runs
     under runs/), translated back into the legacy section rows so the
     gates/report below are unchanged. Per thread count, one untimed
     warm-up per contender, ROUNDS rounds, order rotated each round.
     t1: residue A, residue A2, ggml G, ggml G2 -> residue A/A, ggml A/A and
     the paired rattle/ggml ratio. t>1: ggml G, ggml G2 via the legacy
     section runner (engine-v20-residue bench arm is single-threaded, so
     only ggml scales; host-noise check + ggml scaling, never a rattle
     claim). Deviations from the pre-Phase-3 t1 runner: pp/tg are separate
     metric-shape invocations, ggml parsed from its table (not -o json),
     per-run steal% not captured (wall/load/raw kept).
  7. results.json + summary.md, everything labelled [<label> tN].

Exit codes: 0 quotable (every A/A IQR within the gate), 3 noisy host
(an A/A IQR above the gate; with --noisy flag this still exits 0 but
the verdict says NOT QUOTABLE), 4 correctness gate failed (QA, gen_sha,
simplify notes, a contender rc != 0), 5 setup failed (download, sha,
build).
"""
import argparse
import hashlib
import json
import os
import re
import statistics as st
import subprocess
import sys
import time
import zipfile

# ---- pins (keep in step with notebooks/ and docs/LLAMA-RESTORE.md) ----
RELEASE = ("https://github.com/jon44ai-svg/llm.rattle/releases/download/"
           "rattle-compiler-qwen3-2026-12-27")
COMPILER_ZIP = ("rattle-01736db1.zip",
                "35d46ee28d5b50cce5ce7da4093710fa90a73f38b44efecd3ecfe10b1718f6c4")
COMPILER_BIN_SHA = "42eebc1404734ae66549a4876db684bc986e8d9477edba310efeea11983106bf"
MODEL = ("Qwen3-0.6B-Q4_K_M.gguf",
         "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a")
LLAMA_URL = ("https://github.com/ggml-org/llama.cpp/releases/download/b13368/"
             "llama-b13368-bin-ubuntu-x64.tar.gz")
LLAMA_SHA = "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"
OPENRATTLE_TARBALL = ("https://codeload.github.com/openrattleorg/rattle/tar.gz/"
                      "01736db1beb1a38876fbae7bb98eecb1c5528c08")
OPENRATTLE_TARBALL_SHA = "7cba1e9e8121f85feb6b2da1cea56882219089c479bb2c6ac2a78764e1cb67fe"  # measured 2027-01-01; fetch-by-SHA prompts for auth (s743)
OPENRATTLE_COMMIT = "01736db1beb1a38876fbae7bb98eecb1c5528c08"
ENGINE_DIR = "engine-v20-residue"
STACK_DIR = "engine-v20-stack"  # s701 candidate (s697 B-tile + s709 diet2)
GEN_SHA_BENCH = "6f9867799d6f"   # pp128 gen128 repack, bench-fair5 / s309
GEN_SHA_QA = "1b5d1aac0789"      # Paris gen32 orig-drop, s309

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
W = "/root/w"


class Fail(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code = code


def log(msg):
    print(f"[pod_bench {time.strftime('%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True,
                          text=True, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def fetch(url, dest, want):
    if os.path.exists(dest) and sha256(dest) == want:
        return dest
    r = sh(["curl", "-fsSL", "--retry", "3", "-o", dest, url])
    if r.returncode != 0:
        raise Fail(5, f"download failed {url}: {r.stderr[-500:]}")
    got = sha256(dest)
    if got != want:
        raise Fail(5, f"sha256 mismatch {os.path.basename(dest)}: {got} != {want}")
    log(f"ok {os.path.basename(dest)} sha256 {got[:8]}...{got[-4:]}")
    return dest


# ---------------------------------------------------------------- machine
def read(path, default=""):
    try:
        return open(path).read().strip()
    except OSError:
        return default


def parse_cpulist(s):
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def machine():
    cpus = sorted(os.sched_getaffinity(0))
    cores = {}  # sibling-set -> cpus of ours in it
    for c in cpus:
        sib = read(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list", str(c))
        cores.setdefault(sib, []).append(c)
    phys = sorted(sorted(v) for v in cores.values())
    flags = read("/proc/cpuinfo").split("flags", 1)[-1].split("\n", 1)[0].split()
    model = re.search(r"model name\s*:\s*(.*)", read("/proc/cpuinfo"))
    info = {
        "cpu_model": model.group(1) if model else None,
        "simd_flags": sorted(f for f in flags if f.startswith(("avx", "amx", "fma"))),
        # ggml picks its CPU backend by ISA (zen4 = AVX-512, haswell =
        # AVX2), and that moves the rattle/ggml ratio: compare runs only
        # within one ISA class (first workflow run, 2026-12-27).
        "avx512f": "avx512f" in flags,
        "cpuset": cpus,
        "physical_cores": phys,  # each entry: our cpus sharing one core
        "cgroup_cpu_max": read("/sys/fs/cgroup/cpu.max", None),
        "cpuset_effective": read("/sys/fs/cgroup/cpuset.cpus.effective", None),
        "loadavg_start": read("/proc/loadavg"),
        "kernel": os.uname().release,
        "python": sys.version.split()[0],
        "lscpu": sh("lscpu").stdout,
    }
    return info


def pin_sets(info, threads):
    """One thread per physical core first; SMT siblings only past that."""
    phys = info["physical_cores"]
    sets = {}
    for t in threads:
        if t <= len(phys):
            cpus, smt = [c[0] for c in phys[:t]], False
        else:
            flat = [c for core in phys for c in core]
            if t > len(flat):
                raise Fail(5, f"t{t} asked but the pod has only {len(flat)} cpus")
            # fill each core's siblings in order, after first threads
            firsts = [c[0] for c in phys]
            rest = [c for core in phys for c in core[1:]]
            cpus, smt = (firsts + rest)[:t], True
        sets[t] = {"cpus": ",".join(map(str, cpus)), "smt": smt}
    return sets


# ---------------------------------------------------------------- setup
def setup(nproc, candidate="none"):
    os.makedirs(W, exist_ok=True)
    zp = fetch(f"{RELEASE}/{COMPILER_ZIP[0]}", f"{W}/{COMPILER_ZIP[0]}", COMPILER_ZIP[1])
    model = fetch(f"{RELEASE}/{MODEL[0]}", f"{W}/{MODEL[0]}", MODEL[1])
    tgz = fetch(LLAMA_URL, f"{W}/llama-b13368.tar.gz", LLAMA_SHA)
    with zipfile.ZipFile(zp) as z:
        if z.namelist() != ["rattle"]:
            raise Fail(5, f"unexpected compiler zip contents {z.namelist()}")
        z.extract("rattle", W)
    if sha256(f"{W}/rattle") != COMPILER_BIN_SHA:
        raise Fail(5, "compiler binary sha256 mismatch")
    os.chmod(f"{W}/rattle", 0o755)
    r = sh(["tar", "xzf", tgz, "-C", W])
    if r.returncode != 0:
        raise Fail(5, f"llama tar extract failed: {r.stderr[-300:]}")
    found = sh(["find", W, "-name", "llama-bench", "-type", "f"]).stdout.split()
    if not found:
        raise Fail(5, "llama-bench not found in the b13368 tarball")
    llama_bench = found[0]
    # Open Rattle source at the pinned commit (stdlib crates for the build)
    orr = f"{W}/openrattle"
    if not os.path.exists(f"{orr}/.pin-{OPENRATTLE_COMMIT}"):
        tgz = fetch(OPENRATTLE_TARBALL, f"{W}/openrattle.tar.gz",
                    OPENRATTLE_TARBALL_SHA)
        os.makedirs(orr, exist_ok=True)
        r = sh(["tar", "xzf", tgz, "-C", orr, "--strip-components=1"])
        if r.returncode != 0:
            raise Fail(5, f"openrattle tar failed: {r.stderr[-300:]}")
        open(f"{orr}/.pin-{OPENRATTLE_COMMIT}", "w").write(OPENRATTLE_COMMIT)
    if not os.path.isdir(f"{orr}/rattle"):
        raise Fail(5, "openrattle tarball missing rattle/ stdlib root")
    root = f"{orr}/rattle"
    os.makedirs(f"{root}/build", exist_ok=True)
    sh(["cp", f"{W}/rattle", f"{root}/build/rattle"])
    # shipped engine-v20-residue via its build.py (foreign decode+prefill
    # VNNI TUs, cc image link); same route as bench.yml build-actions.sh
    def build_engine(dir_name, out_name, tag):
        src = os.path.join(HERE, dir_name, "engine.rt")
        outdir = f"{W}/{tag}build"
        out = f"{outdir}/{out_name}"
        env = dict(os.environ, OPENRATTLE_ROOT=root, OUT=outdir)
        t0 = time.time()
        r = subprocess.run(["python3", os.path.join(HERE, dir_name, "build.py")],
                           capture_output=True, text=True, env=env)
        blog = r.stdout + r.stderr
        open(f"{OUT}/build-{tag}.log", "w").write(blog)
        if tag == "residue":
            open(f"{OUT}/build.log", "w").write(blog)
        if r.returncode != 0:
            raise Fail(5, f"{tag} build failed rc={r.returncode}: {blog[-800:]}")
        notes = blog.count("simplify")
        log(f"{tag} built in {time.time() - t0:.0f}s, simplify notes {notes}")
        return out, src, notes, round(time.time() - t0, 1)
    out, src, notes, build_s = build_engine(ENGINE_DIR, "engine_residue", "residue")
    ret = {"model": model, "engine": out, "llama_bench": llama_bench,
           "engine_rt_sha256": sha256(src), "engine_bin_sha256": sha256(out),
           "simplify_notes": notes, "build_s": build_s}
    if candidate in ("stack", "btile"):
        cdir = STACK_DIR if candidate == "stack" else "engine-v20-btile"
        cbin = "engine_stack" if candidate == "stack" else "engine_btile"
        sout, ssrc, snotes, sbuild_s = build_engine(cdir, cbin, "stack")
        ret.update(engine_stack=sout, stack_rt_sha256=sha256(ssrc),
                   stack_bin_sha256=sha256(sout),
                   stack_simplify_notes=snotes, stack_build_s=sbuild_s)
    return ret


# ---------------------------------------------------------------- runs
def stat(cpus):
    d = {}
    want = {"cpu" + c for c in cpus}
    for ln in open("/proc/stat"):
        p = ln.split()
        if p[0] in want:
            v = list(map(int, p[1:]))
            d[p[0]] = (sum(v), v[7])
    return d


def parse_engine(text):
    m = re.search(r"prefill_tok_s=([\d.]+) .*decode_tok_s=([\d.]+)", text)
    g = [ln.split()[2] for ln in text.splitlines() if ln.startswith("gen ")]
    return {"pp": float(m.group(1)) if m else None,
            "tg": float(m.group(2)) if m else None,
            "gen_sha": hashlib.sha256(",".join(g).encode()).hexdigest()[:12]}


def parse_ggml(text):
    try:
        j = json.loads(text[text.index("["):text.rindex("]") + 1])
        pp = next(x["avg_ts"] for x in j if x["n_prompt"] == 128 and x["n_gen"] == 0)
        tg = next(x["avg_ts"] for x in j if x["n_gen"] == 128 and x["n_prompt"] == 0)
    except (ValueError, StopIteration, KeyError):
        pp = tg = None
    be = re.search(r"loaded CPU backend from (\S+)", text)
    return {"pp": pp, "tg": tg,
            "backend": os.path.basename(be.group(1)) if be else None}


def run(tag, cmd, cpus, engine):
    c = cpus.split(",")
    s0, t0 = stat(c), time.time()
    r = subprocess.run(["taskset", "-c", cpus] + cmd, capture_output=True, text=True)
    s1 = stat(c)
    txt = r.stdout + "\n" + r.stderr
    open(f"{OUT}/runs/{tag}.txt", "w").write(txt)
    res = parse_engine(txt) if engine else parse_ggml(txt)
    dtot = sum(s1[k][0] - s0[k][0] for k in s0)
    dst = sum(s1[k][1] - s0[k][1] for k in s0)
    res.update(tag=tag, rc=r.returncode, wall=round(time.time() - t0, 2),
               steal_pct=round(100 * dst / dtot, 3) if dtot else None,
               load=read("/proc/loadavg").split()[0], cpus=cpus)
    print(json.dumps(res), flush=True)
    return res


def iqr_pct(v):
    if len(v) < 4:
        return None
    q = st.quantiles(v, n=4, method="inclusive")
    md = st.median(v)
    return round(100 * (q[2] - q[0]) / md, 2) if md else None


def paired(rows, a, b, met):
    """Per-round ratio b/a; rounds where either side failed are skipped."""
    by = {(r["name"], r["round"]): r.get(met) for r in rows}
    rounds = sorted({r["round"] for r in rows})
    return [by[(b, j)] / by[(a, j)] for j in rounds
            if by.get((a, j)) and by.get((b, j))]


def section(t, pin, contenders, rounds, prefix=""):
    names = list(contenders)
    for n in names:  # one untimed warm-up per contender
        run(f"{prefix}t{t}_warm_{n}", contenders[n][0], pin, contenders[n][1])
    rows = []
    for i in range(rounds):
        k = i % len(names)
        for n in names[k:] + names[:k]:
            x = run(f"{prefix}t{t}_r{i + 1}_{n}", contenders[n][0], pin, contenders[n][1])
            x.update(name=n, round=i + 1)
            rows.append(x)
    return rows


def summarize(t, rows, pairs):
    out = {"contenders": {}, "aa": {}, "ratio": {}}
    for n in sorted({r["name"] for r in rows}):
        rs = [r for r in rows if r["name"] == n]
        d = {}
        for met in ("pp", "tg"):
            v = [r[met] for r in rs if r.get(met)]
            if v:
                md = st.median(v)
                d[met] = {"median": round(md, 2), "min": round(min(v), 2),
                          "max": round(max(v), 2), "n": len(v),
                          # a "collapse" = a run under half its own median
                          "collapsed_runs": sum(1 for x in v if x < 0.5 * md)}
        d["rc_nonzero"] = sum(1 for r in rs if r["rc"] != 0)
        d["steal_max_pct"] = max((r["steal_pct"] or 0) for r in rs)
        d["load_median"] = st.median(float(r["load"]) for r in rs)
        out["contenders"][n] = d
    for kind, (a, b) in pairs.items():
        for met in ("pp", "tg"):
            pr = paired(rows, a, b, met)
            if not pr:
                continue
            ent = {"pair": f"{b}/{a}", "median": round(st.median(pr), 4),
                   "iqr_pct": iqr_pct(pr), "min": round(min(pr), 4),
                   "max": round(max(pr), 4), "n": len(pr)}
            (out["aa"] if kind.startswith("aa") else out["ratio"]).setdefault(kind, {})[met] = ent
    return out


def harness_rows(result, raw_dir=None):
    """bench-result/1 (bench-runpod/manifest.json) -> legacy section rows.

    Names: A/A2 residue, G ggml, harness auto A/A G__aa -> G2. pp/tg come
    from their metric shapes, merged by (name, round)."""
    backend = None
    if raw_dir and os.path.isdir(raw_dir):
        for fn in sorted(os.listdir(raw_dir)):
            m = re.search(r"loaded CPU backend from (\S+)",
                          read(os.path.join(raw_dir, fn)))
            if m:
                backend = os.path.basename(m.group(1)); break
    rows = {}
    for shape in result["shapes"].values():
        met = shape["shape"].get("metric")
        for name, entry in shape["targets"].items():
            legacy = {"G__aa": "G2", "residue__aa": "residue2"}.get(name, name)
            for i, det in enumerate(entry.get("rounds_detail") or []):
                r = rows.setdefault((legacy, i + 1),
                                    {"name": legacy, "round": i + 1, "rc": 0,
                                     "steal_pct": None, "load": "0"})
                r[met] = det["value"]
                if det.get("gen_sha"):
                    r["gen_sha"] = det["gen_sha"]
                if legacy.startswith("G") and backend:
                    r["backend"] = backend
                r["wall"] = det.get("wall_s")
                if det.get("loadavg1") is not None:
                    r["load"] = str(det["loadavg1"])
    return [rows[k] for k in sorted(rows, key=lambda k: (k[1], k[0]))]


def harness_rows_by_shape(result, raw_dir=None):
    """Like harness_rows but split pp128/pp512 shape groups (s701 stack
    manifest has both; merging would overwrite pp/tg by round)."""
    groups = {}
    for shape_name, shape in result["shapes"].items():
        grp = shape_name.split("-")[0]
        sub = {"shapes": {shape_name: shape}}
        rows = harness_rows(sub, raw_dir)
        merged = {(r["name"], r["round"]): r for r in groups.get(grp, [])}
        for r in rows:
            merged.setdefault((r["name"], r["round"]), r).update(r)
        groups[grp] = [merged[k] for k in sorted(merged, key=lambda k: (k[1], k[0]))]
    return groups


def run_harness_t1(pin, rounds, label, hypotheses, model, engine, llama_bench,
                   candidate="none", engine_stack=""):
    """t1 section via bench/harness + committed manifest (s713).

    Identity failure / run error -> Fail(4), the old correctness-gate code;
    A/A IQR and quotability stay judged by the caller from the rows."""
    manifest = ("bench-runpod/manifest-stack.json" if candidate in ("stack", "btile")
                else "bench-runpod/manifest.json")
    cmd = ["python3", "-I", "bench/harness/harness.py", manifest,
           "--rounds", str(rounds), "--exit-on", "identity",
           "--var", f"machine=[{label} t1]", "--var", f"hypotheses={hypotheses}",
           "--var", f"model={model}", "--var", f"engine={engine}",
           "--var", f"llama_bench={llama_bench}", "--var", f"cpu={pin}",
           "--var", f"engine_stack={engine_stack}",
           "--out", f"{OUT}/bench-result.json",
           "--summary-md", f"{OUT}/bench-summary.md",
           "--raw-dir", f"{OUT}/runs"]
    log("harness t1: " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    open(f"{OUT}/harness.log", "w").write(r.stdout + r.stderr)
    print(r.stdout, flush=True)
    if r.returncode != 0:
        raise Fail(4, f"harness t1 failed rc={r.returncode}: "
                      f"{(r.stdout + r.stderr)[-800:]}")
    result = json.load(open(f"{OUT}/bench-result.json"))
    if result.get("schema") != "bench-result/1":
        raise Fail(4, f"harness result schema {result.get('schema')!r} != bench-result/1")
    return harness_rows_by_shape(result, f"{OUT}/runs")


# ---------------------------------------------------------------- main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, help="e.g. runpod-cpu3c-8")
    ap.add_argument("--threads", default="1,2,4")
    ap.add_argument("--rounds", type=int, default=15)
    ap.add_argument("--preflight-rounds", type=int, default=5)
    ap.add_argument("--aa-gate", type=float, default=3.0,
                    help="max A/A paired-ratio IQR %% for a quotable run")
    ap.add_argument("--noisy", choices=("fail", "flag"), default="fail")
    ap.add_argument("--candidate", choices=("none", "stack", "btile"), default="none",
                    help="stack = s701 engine-v20-stack arm vs residue vs ggml")
    ap.add_argument("--hypotheses",
                    default="bench-runpod/hypotheses/cpu3c-8-t1-eu-ro-1.md",
                    help="committed hypotheses file for the harness manifest")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    threads = sorted({int(x) for x in a.threads.split(",") if x})
    res = {"label": a.label, "args": vars(a), "started_utc": time.strftime(
        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "gates": {}, "sections": {}}

    def save():
        json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)

    code = 0
    try:
        res["commit"] = sh(["git", "-C", HERE, "rev-parse", "HEAD"]).stdout.strip()
        info = machine()
        res["machine"] = {k: v for k, v in info.items() if k != "lscpu"}
        open(f"{OUT}/lscpu.txt", "w").write(info["lscpu"])
        log(f"cpu {info['cpu_model']}; cpuset {info['cpuset']}; "
            f"physical cores {info['physical_cores']}; cpu.max {info['cgroup_cpu_max']}")
        pins = pin_sets(info, threads)
        res["pins"] = {f"t{t}": p for t, p in pins.items()}
        save()
        s = setup(len(info["cpuset"]), a.candidate)
        res["build"] = {k: v for k, v in s.items()
                        if k not in ("model", "engine", "llama_bench", "engine_stack")}
        res["gates"]["simplify_notes_le3"] = s["simplify_notes"] <= 3  # residue known 3 (README)
        if a.candidate in ("stack", "btile"):
            res["gates"]["stack_simplify_notes_le3"] = s["stack_simplify_notes"] <= 3
        save()
        if s["simplify_notes"] > 3 or s.get("stack_simplify_notes", 0) > 3:
            raise Fail(4, f"simplify notes residue={s['simplify_notes']} "
                          f"stack={s.get('stack_simplify_notes')} (>3 known)")
        M, V, G = s["model"], s["engine"], s["llama_bench"]
        env_ld = os.path.dirname(G)
        os.environ["LD_LIBRARY_PATH"] = env_ld + ":" + os.environ.get("LD_LIBRARY_PATH", "")

        # Paris QA gate
        r = sh([V, M, "--prompt", "What is the capital of France?", "--gen", "32",
                "--prefill", "orig-drop", "--vnni", "auto"])
        open(f"{OUT}/qa.txt", "w").write(r.stdout + r.stderr)
        text = r.stdout.split("text_begin\n")[-1].split("\ntext_end")[0]
        qa_sha = parse_engine(r.stdout)["gen_sha"]
        res["gates"]["qa_paris"] = r.returncode == 0 and "Paris" in text
        res["gates"]["qa_gen_sha"] = qa_sha
        log(f"QA rc={r.returncode} gen_sha={qa_sha} text={text.strip()[:80]!r}")
        save()
        if not res["gates"]["qa_paris"]:
            raise Fail(4, "Paris QA gate failed")
        if a.candidate in ("stack", "btile"):
            r = sh([s["engine_stack"], M, "--prompt", "What is the capital of France?",
                    "--gen", "32", "--prefill", "orig-drop", "--vnni", "auto"])
            open(f"{OUT}/qa-stack.txt", "w").write(r.stdout + r.stderr)
            text = r.stdout.split("text_begin\n")[-1].split("\ntext_end")[0]
            res["gates"]["qa_stack_paris"] = r.returncode == 0 and "Paris" in text
            res["gates"]["qa_stack_gen_sha"] = parse_engine(r.stdout)["gen_sha"]
            log(f"stack QA rc={r.returncode} gen_sha={res['gates']['qa_stack_gen_sha']}")
            save()
            if not res["gates"]["qa_stack_paris"]:
                raise Fail(4, "stack Paris QA gate failed")

        def gg(t):
            return ([G, "-m", M, "-p", "128", "-n", "128", "-r", "1", "-t", str(t),
                     "-ngl", "0", "-o", "json"], False)

        tmax = max(threads)
        if a.preflight_rounds > 0:
            if a.candidate in ("stack", "btile"):
                # Reprio#2: residue A/A preflight first (IQR<=3 or abort).
                ids = ",".join(open(os.path.join(
                    HERE, ENGINE_DIR, "ids_pp128.txt")).read().split())
                eng = ([V, M, "--ids", ids, "--gen", "128", "--chunk", "128",
                        "--vnni", "auto"], True)
                log(f"preflight: residue A/A at t1, {a.preflight_rounds} rounds")
                rows = section(1, pins[1]["cpus"], {"A": eng, "A2": eng},
                               a.preflight_rounds, prefix="pre_")
                pre = summarize(1, rows, {"aa_residue": ("A", "A2")})
                pre_t = 1
            else:
                log(f"preflight: ggml A/A at t{tmax}, {a.preflight_rounds} rounds")
                rows = section(tmax, pins[tmax]["cpus"], {"G": gg(tmax), "G2": gg(tmax)},
                               a.preflight_rounds, prefix="pre_")
                pre = summarize(tmax, rows, {"aa_ggml": ("G", "G2")})
                pre_t = tmax
            res["preflight"] = {"t": pre_t, **pre}
            worst = max((v["iqr_pct"] or 0) for kind in pre["aa"].values()
                        for v in kind.values())
            res["gates"]["preflight_aa_iqr_max_pct"] = worst
            save()
            log(f"preflight worst A/A IQR {worst}% (gate {a.aa_gate}%)")
            if worst > a.aa_gate and a.noisy == "fail":
                raise Fail(3, f"preflight: host noisy (A/A IQR {worst}% > {a.aa_gate}%); "
                              "stopped before the full bench to save money")

        t1_aa_clean = None
        for t in threads:
            pin = pins[t]["cpus"]
            if t > 1 and a.candidate in ("stack", "btile") and t1_aa_clean is not True:
                # s704 ride-along only if t1 A/A clean (Reprio#2).
                res["ride_along_skipped"] = (
                    f"t{t} skipped: t1 A/A not clean (clean={t1_aa_clean})")
                log(res["ride_along_skipped"]); save(); continue
            if t == 1:
                groups = run_harness_t1(pin, a.rounds, a.label, a.hypotheses,
                                        M, V, G, a.candidate,
                                        s.get("engine_stack", ""))
                if a.candidate in ("stack", "btile"):
                    pairs = {"aa_residue": ("residue", "residue2"),
                             "aa_ggml": ("ggml", "ggml2"),
                             "stack_over_residue": ("residue", "stack"),
                             "rattle_over_ggml": ("ggml", "residue"),
                             "stack_over_ggml": ("ggml", "stack")}
                    for grp in sorted(groups):
                        sec = summarize(t, groups[grp], pairs)
                        res["sections"][f"t1_{grp}"] = {
                            "cpus": pin, "smt": pins[t]["smt"], **sec,
                            "rows": groups[grp]}
                    aa_vals = [v["iqr_pct"] or 0
                               for sec in res["sections"].values()
                               for kind in sec["aa"].values() for v in kind.values()]
                    t1_aa_clean = bool(aa_vals) and max(aa_vals) <= a.aa_gate
                    log(f"t1 A/A max IQR {max(aa_vals) if aa_vals else None}% "
                        f"clean={t1_aa_clean}")
                    save(); continue
                pairs = {"aa_residue": ("A", "A2"), "aa_ggml": ("G", "G2"),
                         "rattle_over_ggml": ("G", "A")}
                log(f"section t1 on cpus {pin}: harness A/A2/G/G2 x {a.rounds} rounds")
                rows = groups.get("pp128", [])
            else:
                cs = {"G": gg(t), "G2": gg(t)}
                pairs = {"aa_ggml": ("G", "G2")}
                log(f"section t{t} on cpus {pin}{' (SMT)' if pins[t]['smt'] else ''}: "
                    f"{list(cs)} x {a.rounds} rounds")
                rows = section(t, pin, cs, a.rounds)
            res["sections"][f"t{t}"] = {"cpus": pin, "smt": pins[t]["smt"],
                                        **summarize(t, rows, pairs), "rows": rows}
            save()

        # gates
        shas = sorted({r["gen_sha"] for sec in res["sections"].values()
                       for r in sec["rows"]
                       if r["name"] in ("A", "A2", "residue", "residue2", "stack")
                       and r.get("gen_sha")})
        res["gates"]["bench_gen_sha_set"] = shas
        res["gates"]["ggml_backends"] = sorted({r.get("backend") for sec in res["sections"].values()
                                                 for r in sec["rows"] if r.get("backend")})
        rc_bad = sum(c["rc_nonzero"] for sec in res["sections"].values()
                     for c in sec["contenders"].values())
        res["gates"]["rc_nonzero_runs"] = rc_bad
        aa = [v["iqr_pct"] or 0 for sec in res["sections"].values()
              for kind in sec["aa"].values() for v in kind.values()]
        res["gates"]["aa_iqr_max_pct"] = max(aa) if aa else None
        res["gates"]["aa_gate_pct"] = a.aa_gate
        # pp128 sha pinned; pp512 sha differs by prompt, equality only.
        pp128_shas = sorted({r["gen_sha"] for name, sec in res["sections"].items()
                             if "pp512" not in name for r in sec["rows"]
                             if r["name"] in ("A", "A2", "residue", "residue2", "stack")
                             and r.get("gen_sha")})
        pp512_shas = sorted({r["gen_sha"] for name, sec in res["sections"].items()
                             if "pp512" in name for r in sec["rows"]
                             if r["name"] in ("residue", "residue2", "stack")
                             and r.get("gen_sha")})
        res["gates"]["bench_gen_sha_pp128"] = pp128_shas
        res["gates"]["bench_gen_sha_pp512"] = pp512_shas
        if (pp128_shas and pp128_shas != [GEN_SHA_BENCH]) or len(pp512_shas) > 1 or rc_bad:
            raise Fail(4, f"correctness gate: pp128 gen_sha {pp128_shas} "
                          f"(want {GEN_SHA_BENCH}), pp512 {pp512_shas}, "
                          f"{rc_bad} runs rc!=0")
        if aa and max(aa) > a.aa_gate:
            code = 3 if a.noisy == "fail" else 0
            res["verdict"] = (f"NOT QUOTABLE: host noisy, A/A IQR {max(aa)}% > "
                              f"{a.aa_gate}%")
        else:
            res["verdict"] = f"QUOTABLE (paired ratios only): A/A IQR max {max(aa) if aa else 'n/a'}%"
    except Fail as e:
        code = e.code
        res["verdict"] = f"FAILED ({e.code}): {e}"
        log(res["verdict"])
    except Exception as e:  # unexpected: still leave results behind
        code = 5
        res["verdict"] = f"FAILED (5): {type(e).__name__}: {e}"
        log(res["verdict"])
    res["exit_code"] = code
    res["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    res["machine_loadavg_end"] = read("/proc/loadavg")
    save()
    log(f"verdict: {res.get('verdict')}")
    return code


if __name__ == "__main__":
    sys.exit(main())
