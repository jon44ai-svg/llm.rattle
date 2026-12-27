#!/usr/bin/env python3
"""Pod-side bench for .github/workflows/runpod-bench.yml (stdlib only).

Runs inside a Runpod CPU pod (image runpod/base:3.1.1-ubuntu2404), from a
shallow checkout of the commit that triggered the workflow. It does the
whole 2026-12-27 probe procedure end to end, unattended:

  1. machine report (CPU model, flags, cgroup quota, cpuset, SMT siblings)
  2. download + sha256-verify the compiler zip and model (llm.rattle
     release) and the llama.cpp b13368 prebuilt (ggml-org release)
  3. fetch Open Rattle at the pinned commit, build engine-v17 unproved
     -O3 (gate: zero `simplify` notes)
  4. Paris QA gate
  5. optional preflight A/A (ggml vs ggml at the highest thread count):
     a noisy host is caught before the long bench is paid for
  6. the bench itself, same method as bench-runpod/rp_bench.py (s309
     probe): per thread count, one untimed warm-up per contender, ROUNDS
     rounds with the order rotated each round, per-run /proc/stat steal.
     t1: v17 A, v17 A2, ggml G, ggml G2 -> v17 A/A, ggml A/A and the
     paired rattle/ggml ratio. t>1: ggml G, ggml G2 (engine-v17 is
     single-threaded, so only ggml scales; these rows are the host-noise
     check and ggml scaling, never a rattle claim).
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
OPENRATTLE_REPO = "https://github.com/openrattleorg/rattle.git"
OPENRATTLE_COMMIT = "01736db1beb1a38876fbae7bb98eecb1c5528c08"
ENGINE_DIR = "engine-v17"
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
def setup(nproc):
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
    if not os.path.exists(f"{orr}/.git"):
        for c in (["git", "init", "-q", orr],
                  ["git", "-C", orr, "remote", "add", "origin", OPENRATTLE_REPO],
                  ["git", "-C", orr, "fetch", "-q", "--depth", "1", "origin", OPENRATTLE_COMMIT],
                  ["git", "-C", orr, "checkout", "-q", "FETCH_HEAD"]):
            r = sh(c)
            if r.returncode != 0:
                raise Fail(5, f"{' '.join(c)} failed: {r.stderr[-300:]}")
    head = sh(["git", "-C", orr, "rev-parse", "HEAD"]).stdout.strip()
    if head != OPENRATTLE_COMMIT:
        raise Fail(5, f"openrattle HEAD {head} != pin")
    root = f"{orr}/rattle"
    os.makedirs(f"{root}/build", exist_ok=True)
    sh(["cp", f"{W}/rattle", f"{root}/build/rattle"])
    # engine-v17 unproved -O3 (same command as the Colab notebook)
    src = os.path.join(HERE, ENGINE_DIR, "engine.rt")
    out = f"{W}/engine_v17"
    cmd = ["build/rattle", "build", "--unproved", "-O3", "--threads", str(min(4, nproc)),
           "--crate-name", "engine_v17", "--output", out,
           "--library-crates", "core,os,access,heap,global,alloc,std,mapped",
           "core=library/core/src/lib.rt",
           "os=library/os/src/lib.rt,core",
           "access=library/access/src/lib.rt,core,os",
           "heap=library/heap/src/lib.rt,core,access,os",
           "global=library/global/src/lib.rt,core",
           "alloc=library/alloc/src/lib.rt,core,global",
           "std=library/std/src/lib.rt,core,access,alloc,global,heap,os",
           "mapped=library/mapped/src/lib.rt,core",
           f"engine_v17={src},core,std,mapped"]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    blog = r.stdout + r.stderr
    open(f"{OUT}/build.log", "w").write(blog)
    if r.returncode != 0:
        raise Fail(5, f"engine build failed rc={r.returncode}: {blog[-800:]}")
    notes = blog.count("simplify")
    log(f"engine built in {time.time() - t0:.0f}s, simplify notes {notes}")
    return {"model": model, "engine": out, "llama_bench": llama_bench,
            "engine_rt_sha256": sha256(src), "engine_bin_sha256": sha256(out),
            "simplify_notes": notes, "build_s": round(time.time() - t0, 1)}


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
        s = setup(len(info["cpuset"]))
        res["build"] = {k: v for k, v in s.items() if k not in ("model", "engine", "llama_bench")}
        res["gates"]["simplify_notes_zero"] = s["simplify_notes"] == 0
        save()
        if s["simplify_notes"]:
            raise Fail(4, f"{s['simplify_notes']} simplify notes in the build log")
        M, V, G = s["model"], s["engine"], s["llama_bench"]
        env_ld = os.path.dirname(G)
        os.environ["LD_LIBRARY_PATH"] = env_ld + ":" + os.environ.get("LD_LIBRARY_PATH", "")

        # Paris QA gate
        r = sh([V, M, "--prompt", "What is the capital of France?", "--gen", "32",
                "--prefill", "orig-drop"])
        open(f"{OUT}/qa.txt", "w").write(r.stdout + r.stderr)
        text = r.stdout.split("text_begin\n")[-1].split("\ntext_end")[0]
        qa_sha = parse_engine(r.stdout)["gen_sha"]
        res["gates"]["qa_paris"] = r.returncode == 0 and "Paris" in text
        res["gates"]["qa_gen_sha"] = qa_sha
        log(f"QA rc={r.returncode} gen_sha={qa_sha} text={text.strip()[:80]!r}")
        save()
        if not res["gates"]["qa_paris"]:
            raise Fail(4, "Paris QA gate failed")

        ids = ",".join(open(os.path.join(HERE, ENGINE_DIR, "ids_pp128.txt")).read().split())
        ev = ([V, M, "--ids", ids, "--gen", "128", "--chunk", "128"], True)

        def gg(t):
            return ([G, "-m", M, "-p", "128", "-n", "128", "-r", "1", "-t", str(t),
                     "-ngl", "0", "-o", "json"], False)

        tmax = max(threads)
        if a.preflight_rounds > 0:
            log(f"preflight: ggml A/A at t{tmax}, {a.preflight_rounds} rounds")
            rows = section(tmax, pins[tmax]["cpus"], {"G": gg(tmax), "G2": gg(tmax)},
                           a.preflight_rounds, prefix="pre_")
            pre = summarize(tmax, rows, {"aa_ggml": ("G", "G2")})
            res["preflight"] = {"t": tmax, **pre}
            worst = max((v["iqr_pct"] or 0) for v in pre["aa"].get("aa_ggml", {}).values())
            res["gates"]["preflight_aa_iqr_max_pct"] = worst
            save()
            log(f"preflight worst A/A IQR {worst}% (gate {a.aa_gate}%)")
            if worst > a.aa_gate and a.noisy == "fail":
                raise Fail(3, f"preflight: host noisy (A/A IQR {worst}% > {a.aa_gate}%); "
                              "stopped before the full bench to save money")

        for t in threads:
            pin = pins[t]["cpus"]
            if t == 1:
                cs = {"A": ev, "A2": ev, "G": gg(1), "G2": gg(1)}
                pairs = {"aa_v17": ("A", "A2"), "aa_ggml": ("G", "G2"),
                         "rattle_over_ggml": ("G", "A")}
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
                       for r in sec["rows"] if r["name"].startswith("A")})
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
        if (shas and shas != [GEN_SHA_BENCH]) or rc_bad:
            raise Fail(4, f"correctness gate: gen_sha {shas} (want {GEN_SHA_BENCH}), "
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
