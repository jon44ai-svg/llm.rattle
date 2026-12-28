#!/usr/bin/env python3
"""Interleaved paired [VM t1] bench: v17 vs v15 decode.

Contenders (taskset -c $CPU default 3; paired same-round
ratio is the claim, absolutes phase-dependent; loadavg
printed per round):
  v15rep/v17rep    --chunk 128 (primary; decode pair_fused
                   beneficiary in both modes, prefill control)
  v15orig/v17orig  --prefill orig-drop --chunk 64 (MODES=both)
PP (128 default, ids_pp128.txt; 512 = pp128 ids x4,
ids_pp512.txt, longer-ctx probe), GEN, ROUNDS, CPU, MODES,
LOGTAG env override. Order rotates by round. Logs
run_pp<PP>gen<GEN><LOGTAG>_<name>_<round>.txt; at pp128
gen128 gen_sha must be single-valued 6f9867799d6f.
"""
import hashlib
import os
import resource
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
V15 = os.path.join(HERE, "..", "archive", "engine-v15", "engine_v15")
V17 = os.path.join(HERE, "engine_v17")
CPU = os.environ.get("CPU", "3")
PP = os.environ.get("PP", "128")
GEN = os.environ.get("GEN", "128")
ROUNDS = int(os.environ.get("ROUNDS", "7"))
MODES = os.environ.get("MODES", "rep")
LOGTAG = os.environ.get("LOGTAG", "")
ALL = {
    "v15rep": [V15, "--chunk", "128"],
    "v17rep": [V17, "--chunk", "128"],
    "v15orig": [V15, "--prefill", "orig-drop", "--chunk", "64"],
    "v17orig": [V17, "--prefill", "orig-drop", "--chunk", "64"],
}
CONTENDERS = {k: v for k, v in ALL.items()
              if MODES == "both" or k.endswith("rep")}
BASE = {"orig": "v15orig", "rep": "v15rep"}


def one(argv):
    out_path, cmd = argv[0], argv[1:]
    with open(out_path, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    rss_kb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    print(f"rc={rc} rss_kb={rss_kb}")
    return rc


def main():
    names = list(CONTENDERS)
    results = {}
    print(f"loadavg_start={os.getloadavg()} cpu={CPU} pp={PP} gen={GEN} "
          f"rounds={ROUNDS} modes={MODES} [VM t1]")
    ids_path = os.path.join(HERE, f"ids_pp{PP}.txt")
    if not os.path.exists(ids_path):
        base = open(os.path.join(HERE, "ids_pp128.txt")).read().split()
        reps = int(PP) // len(base)
        assert reps * len(base) == int(PP), PP
        with open(ids_path, "w") as f:
            f.write(" ".join(base * reps) + "\n")
    csv = ",".join(open(ids_path).read().split())
    assert len(csv.split(",")) == int(PP)
    for rnd in range(1, ROUNDS + 1):
        print(f"loadavg_round{rnd}_start={os.getloadavg()}")
        order = names[rnd - 1:] + names[:rnd - 1]
        for name in order:
            out = os.path.join(
                HERE, f"run_pp{PP}gen{GEN}{LOGTAG}_{name}_{rnd}.txt")
            exe_args = CONTENDERS[name]
            cmd = [sys.executable, os.path.abspath(__file__), "--one",
                   out, "taskset", "-c", CPU, exe_args[0], MODEL,
                   "--ids", csv, "--gen", GEN] + exe_args[1:]
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            wall = time.time() - t0
            lines = open(out).read().splitlines()
            keep = [ln for ln in lines if ln.startswith(
                ("weights ", "rss ", "v15 ", "v17 ", "timing ",
                 "checksum ", "done "))]
            gen = [ln.split()[2] for ln in lines
                   if ln.startswith("gen ")]
            gh = hashlib.sha256(",".join(gen).encode()).hexdigest()[:12]
            pp = dec = None
            for ln in lines:
                if ln.startswith("timing "):
                    kv = dict(p.split("=", 1) for p in ln.split()[1:]
                              if "=" in p)
                    pp = float(kv["prefill_tok_s"])
                    dec = float(kv["decode_tok_s"])
            rss = int(r.stdout.strip().split("rss_kb=")[1])
            results.setdefault(name, []).append((rnd, pp, dec, rss, gh))
            print(f"[pp{PP}gen{GEN} round{rnd} {name}] "
                  f"{r.stdout.strip()} wall_s={wall:.1f} "
                  f"gen_n={len(gen)} gen_sha={gh}")
            for ln in keep:
                print(f"  {ln}")
            sys.stdout.flush()
    print(f"loadavg_end={os.getloadavg()}")
    print("\n== summary [VM t1]: tok/s median [range], paired ratio vs v15 same mode")
    shas = {v[4] for vs in results.values() for v in vs}
    print(f"pp{PP}gen{GEN}: gen_sha set={sorted(shas)}")
    for name in names:
        vs = results[name]
        mode = "orig" if name.endswith("orig") else "rep"
        base = {v[0]: v for v in results[BASE[mode]]}
        pp_r = [v[1] / base[v[0]][1] for v in vs]
        dec_r = [v[2] / base[v[0]][2] for v in vs]
        pps = [v[1] for v in vs]
        decs = [v[2] for v in vs]
        print(f"  {name:8s} pp {statistics.median(pps):6.2f} "
              f"[{min(pps):.2f}-{max(pps):.2f}] "
              f"paired_pp median={statistics.median(pp_r):.3f} "
              f"ratios={[round(x, 3) for x in pp_r]}")
        print(f"  {'':8s} dec {statistics.median(decs):6.2f} "
              f"[{min(decs):.2f}-{max(decs):.2f}] "
              f"paired_dec median={statistics.median(dec_r):.3f} "
              f"ratios={[round(x, 3) for x in dec_r]} "
              f"rss_max_kb={max(v[3] for v in vs)}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.exit(one(sys.argv[2:]))
    main()
