#!/usr/bin/env python3
"""s413/s414 gates (kvauto gates inherited): --kv auto exact boundary [VM t1].

Tiny probe GGUF (context 8192, 1 layer, KV 1024 B/token
f32) for cap 4095/4096/4097: real-model cap4095 f32 KV
alone is 896 MiB and this VM had ~0.98 GB MemAvailable,
so boundary identity is proven where allocation is
trivial; resolution code is model-independent. Real
model: pp128/gen128 auto (cap256) == f32 pin, explicit
f16 == f16 pin, --score auto == f32 corpus lines.
Identity gates are contention-proof; wall times are not
speed claims. Bin in /tmp/s314 (build.sh).
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BIN = os.environ.get("V19", "/tmp/lean51/engine_decode2")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
IDS = ",".join(open(os.path.join(
    ROOT, "engine-v17", "ids_pp128.txt")).read().split())
sys.path.insert(0, os.path.join(ROOT, "fuzz-gguf"))
import metadata_probes as mp  # noqa: E402

fails = []


def gate(label, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'} {label} {detail}", flush=True)
    if not cond:
        fails.append(f"{label} {detail}")


def run(path, args, timeout=900):
    return subprocess.run(["taskset", "-c", "3", BIN, path] + args,
                          capture_output=True, text=True, timeout=timeout)


def banner(r):
    lines = [ln for ln in r.stdout.splitlines()
             if ln.startswith("v19-kvauto ")]
    return lines[0] if lines else ""


def gen_ids(r):
    return [ln.split()[2] for ln in r.stdout.splitlines()
            if ln.startswith("gen ")]


def sha(ids):
    return hashlib.sha256(",".join(ids).encode()).hexdigest()[:12]


def tiny(tmp):
    path = os.path.join(tmp, "tiny.gguf")
    with open(path, "wb") as f:
        f.write(mp.build(config=dict(context=8192)))
    # Exact boundary: prompt 1 id + gen N => cap N+1.
    cases = [(4094, "f32", "cap4095<T4096"),
             (4095, "f16", "cap4096>=T4096"),
             (4096, "f16", "cap4097>=T4096")]
    auto_ids = {}
    for gen, want_kv, want_auto in cases:
        t0 = time.time()
        r = run(path, ["--ids", "97", "--gen", str(gen), "--kv", "auto"])
        b = banner(r)
        auto_ids[gen] = gen_ids(r)
        print(f"[tiny auto gen={gen}] rc={r.returncode} "
              f"wall_s={time.time() - t0:.1f} banner={b}", flush=True)
        gate(f"tiny cap{gen + 1} rc", r.returncode == 0)
        gate(f"tiny cap{gen + 1} resolves {want_kv}",
             f"kv={want_kv} " in b and f"kv_auto={want_auto} " in b, b)
    # Identity vs explicit mode at the boundary caps.
    for gen, mode in ((4094, "f32"), (4095, "f16")):
        r = run(path, ["--ids", "97", "--gen", str(gen), "--kv", mode])
        gate(f"tiny cap{gen + 1} auto ids == explicit {mode}",
             r.returncode == 0 and gen_ids(r) == auto_ids[gen]
             and "kv_auto=off " in banner(r),
             f"auto_sha={sha(auto_ids[gen])} "
             f"explicit_sha={sha(gen_ids(r))} n={len(auto_ids[gen])}")
    # Last --kv flag wins.
    r = run(path, ["--ids", "97", "--gen", "1",
                   "--kv", "auto", "--kv", "f16"])
    gate("override auto then f16", "kv=f16 " in banner(r)
         and "kv_auto=off " in banner(r), banner(r))
    r = run(path, ["--ids", "97", "--gen", "1",
                   "--kv", "f16", "--kv", "auto"])
    gate("override f16 then auto (cap2)",
         "kv=f32 " in banner(r)
         and "kv_auto=cap2<T4096 " in banner(r), banner(r))
    # Bad value rejects, naming all three modes.
    r = run(path, ["--ids", "97", "--gen", "1", "--kv", "auto2"])
    gate("bad --kv auto2 rejects",
         r.returncode != 0
         and "(f32|f16|auto)" in (r.stdout + r.stderr),
         f"rc={r.returncode}")


def real():
    pp = ["--ids", IDS, "--gen", "128", "--chunk", "128"]
    for kv, want_sha, want_auto in (
            ("auto", "6f9867799d6f", "cap256<T4096"),
            ("f16", "4a9dee8c4031", "off")):
        t0 = time.time()
        r = run(MODEL, pp + ["--kv", kv])
        got = sha(gen_ids(r))
        print(f"[pp128gen128 kv={kv}] rc={r.returncode} "
              f"wall_s={time.time() - t0:.1f} gen_sha={got} "
              f"banner={banner(r)}", flush=True)
        gate(f"real kv={kv} rc", r.returncode == 0)
        gate(f"real kv={kv} gen_sha", got == want_sha, got)
        gate(f"real kv={kv} banner auto field",
             f"kv_auto={want_auto} " in banner(r), banner(r))
    # --score auto: cap = prompt+1 << T, so f32 lines exact.
    text = open(os.path.join(ROOT, "bench-perplexity",
                             "text.txt")).read().rstrip("\n")
    r = run(MODEL, ["--raw", "--prompt", text, "--score",
                    "--kv", "auto"])
    got = [ln for ln in r.stdout.splitlines()
           if ln.startswith(("score ", "ppl "))]
    want = [ln for ln in open(os.path.join(
        ROOT, "bench-perplexity", "corpus_logs",
        "gettysburg_v17.txt")).read().splitlines()
        if ln.startswith(("score ", "ppl "))]
    gate("real score auto == f32 corpus lines",
         r.returncode == 0 and got == want and len(got) == 316,
         f"lines={len(got)} ppl={got[-1] if got else None}")


def main():
    if not os.path.isfile(BIN):
        print(f"engine not found: {BIN} (run build.sh)", file=sys.stderr)
        return 2
    print(f"loadavg_start={os.getloadavg()} [VM t1]", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        tiny(tmp)
    real()
    print(f"{'ALL PASS' if not fails else 'FAILURES: ' + str(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
