#!/usr/bin/env python3
"""s454 fair bench on a GitHub Actions runner [GH Actions t1].

Four arms, same session, interleaved (order rotated each round),
Qwen3-0.6B Q4_K_M, pp128 + gen128, single thread pinned with
taskset:
  decode2 = engine-v19-kvauto-decode2 (previous shipped / rollback since s416)
  kvauto  = engine-v19-kvauto (shipped before decode2)
  v19     = engine-v19 (pre-kvauto combined candidate)
  ggml    = llama-bench b13368 -p 128 -n 128 -r 1 -t 1 -ngl 0
Engines run default --kv f32, --prefill orig-drop --chunk 64
(bench-fair6 shape). Hypotheses pre-registered in README.md
(CLAUDE rule 12) before the first dispatch.

Identity gates: every engine run gen_sha == 6f9867799d6f and the
Paris prompt answers Paris; any gate failure exits 4 and the
numbers are not quotable. Ratios are paired per round, median of
pairs, within this Actions session only -- never compare absolutes
to [VM t1] bench-fair6.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shlex
import statistics
import subprocess
import sys
import time

EXPECTED_GEN_SHA = "6f9867799d6f"
LABEL = "[GH Actions t1]"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def loadavg():
    try:
        return open("/proc/loadavg").read().split()[:3]
    except OSError:
        return []


def cpu_info():
    model, flags = None, []
    try:
        text = open("/proc/cpuinfo").read()
        m = re.search(r"model name\s*:\s*(.*)", text)
        model = m.group(1).strip() if m else None
        m = re.search(r"flags\s*:\s*(.*)", text)
        flags = m.group(1).split() if m else []
    except OSError:
        pass
    keep = [f for f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni",
                        "fma", "f16c") if f in flags]
    return {"model": model, "simd": keep, "nproc": os.cpu_count(),
            "kernel": platform.release()}


def parse_engine(text):
    m = re.search(
        r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
        r"prefill_tok_s=([\d.]+) decode_steps=(\d+) decode_s=([\d.]+) "
        r"decode_tok_s=([\d.]+)", text)
    gen = [ln.split()[2] for ln in text.splitlines()
           if ln.startswith("gen ") and len(ln.split()) > 2]
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode())
            .hexdigest()[:12],
            "gen_n": len(gen), "paris": "Paris" in text}


def parse_ggml(text):
    pp = re.search(r"\|\s*pp128\s*\|\s*([\d.]+)\s*±", text)
    tg = re.search(r"\|\s*tg128\s*\|\s*([\d.]+)\s*±", text)
    be = re.search(r"loaded CPU backend from (\S+)", text)
    bd = re.search(r"build: (\S+ \(\d+\))", text)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--candidate")
    ap.add_argument("--candidate-name", default="vnni")
    ap.add_argument("--candidate-args", default="")
    ap.add_argument("--decode2", required=True)
    ap.add_argument("--kvauto", required=True)
    ap.add_argument("--v19", required=True)
    ap.add_argument("--llama-bench", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--cpu", default="0")
    ap.add_argument("--out", default="bench-out")
    args = ap.parse_args()

    ids = open(args.ids).read().split()
    assert len(ids) == 128, f"ids file has {len(ids)} ids, want 128"
    csv = ",".join(ids)
    os.makedirs(args.out, exist_ok=True)

    if not re.fullmatch(r"[a-z0-9_-]+", args.candidate_name):
        ap.error("bad --candidate-name")
    engines = {}
    if args.candidate:
        engines[args.candidate_name] = args.candidate
    engines.update(decode2=args.decode2, kvauto=args.kvauto,
                   v19=args.v19)
    cmds = {name: [exe, args.model, "--ids", csv, "--gen", "128",
                   "--prefill", "orig-drop", "--chunk", "64"]
            for name, exe in engines.items()}
    if args.candidate:
        cmds[args.candidate_name] += shlex.split(args.candidate_args)
    cmds["ggml"] = [args.llama_bench, "-m", args.model, "-p", "128",
                    "-n", "128", "-r", "1", "-t", "1", "-ngl", "0"]
    names = list(cmds)

    meta = {"label": LABEL, "cpu": cpu_info(), "pinned_cpu": args.cpu,
            "rounds": args.rounds,
            "candidate": args.candidate_name if args.candidate else None,
            "candidate_args": args.candidate_args,
            "model_sha256": sha256(args.model),
            "bin_sha256": {n: sha256(p) for n, p in
                           list(engines.items()) +
                           [("ggml", args.llama_bench)]},
            "loadavg_start": loadavg(),
            "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                       time.gmtime())}
    print(json.dumps(meta), flush=True)

    def run(tag, cmd, parse):
        path = os.path.join(args.out, f"run_{tag}.txt")
        before = loadavg()
        t0 = time.time()
        with open(path, "w") as f:
            f.write("$ taskset -c %s %s\n" % (
                args.cpu, " ".join("<ids>" if c == csv else c
                                   for c in cmd)))
            f.flush()
            rc = subprocess.run(["taskset", "-c", args.cpu] + cmd,
                                stdout=f,
                                stderr=subprocess.STDOUT).returncode
        r = parse(open(path).read())
        r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2),
                 load_before=before, load_after=loadavg())
        print(json.dumps(r), flush=True)
        return r

    gates = []
    verify = []
    for name, exe in engines.items():
        r = run(f"verify_{name}_paris",
                [exe, args.model, "--prompt",
                 "What is the capital of France?", "--gen", "32",
                 "--prefill", "orig-drop"] +
                (shlex.split(args.candidate_args)
                 if name == args.candidate_name else []),
                parse_engine)
        r["name"] = name
        verify.append(r)
        if r["rc"] != 0 or not r["paris"]:
            gates.append(f"{name} Paris gate failed rc={r['rc']}")

    results = []
    for i in range(args.rounds):
        order = names[i % len(names):] + names[:i % len(names)]
        for pos, name in enumerate(order, 1):
            r = run(f"t1_r{i + 1}p{pos}_{name}", cmds[name],
                    parse_ggml if name == "ggml" else parse_engine)
            r.update(name=name, round=i + 1, pos=pos)
            results.append(r)
            if r["rc"] != 0 or r["pp"] is None or r["tg"] is None:
                gates.append(f"{name} round {i + 1} rc={r['rc']} "
                             f"pp={r['pp']} tg={r['tg']}")
            if name != "ggml" and r["gen_sha"] != EXPECTED_GEN_SHA:
                gates.append(f"{name} round {i + 1} gen_sha "
                             f"{r['gen_sha']} != {EXPECTED_GEN_SHA}")

    meta["loadavg_end"] = loadavg()
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                    time.gmtime())

    lines, med, summ = [], {}, {"medians": {}, "ratios": {}}
    lines.append(f"{LABEL} cpu={meta['cpu']['model']} "
                 f"simd={','.join(meta['cpu']['simd'])} "
                 f"nproc={meta['cpu']['nproc']} pinned={args.cpu} "
                 f"rounds={args.rounds}")
    lines.append(f"{LABEL} loadavg start={meta['loadavg_start']} "
                 f"end={meta['loadavg_end']}")
    for name in names:
        rs = [r for r in results if r["name"] == name]
        med[name] = {}
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs if r[metric] is not None]
            med[name][metric] = statistics.median(vals) if vals else None
            summ["medians"][f"{name}_{metric}"] = {
                "vals": vals, "median": med[name][metric]}
            lines.append(f"{LABEL} {name} {metric}: vals={vals} "
                         f"median={med[name][metric]}")
    pairs = [("decode2", "ggml"), ("kvauto", "ggml"),
             ("v19", "ggml"), ("decode2", "kvauto"),
             ("kvauto", "v19"), ("decode2", "v19")]
    if args.candidate:
        c = args.candidate_name
        pairs = [(c, "ggml"), (c, "decode2"), (c, "kvauto")] + pairs
    for a, b in pairs:
        for metric in ("pp", "tg"):
            paired = []
            for i in range(1, args.rounds + 1):
                va = next(r[metric] for r in results
                          if r["name"] == a and r["round"] == i)
                vb = next(r[metric] for r in results
                          if r["name"] == b and r["round"] == i)
                if va and vb:
                    paired.append(round(va / vb, 4))
            entry = {"paired": paired,
                     "paired_median": round(
                         statistics.median(paired), 4) if paired else None}
            summ["ratios"][f"{a}/{b}_{metric}"] = entry
            lines.append(f"{LABEL} ratio {a}/{b} {metric}: "
                         f"paired={paired} "
                         f"paired_median={entry['paired_median']}")
    gen_shas = sorted({r["gen_sha"] for r in results
                       if "gen_sha" in r})
    backends = sorted({r["backend"] for r in results
                       if r.get("backend")})
    lines.append(f"{LABEL} gen_sha engines={gen_shas} "
                 f"expected={EXPECTED_GEN_SHA} "
                 f"paris={[v['paris'] for v in verify]} "
                 f"ggml_backend={backends}")
    lines.append(f"{LABEL} gates={'PASS' if not gates else gates}")
    summary = "\n".join(lines)
    print(summary, flush=True)

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"meta": meta, "verify": verify, "runs": results,
                   "summary": summ, "gates": gates}, f, indent=1)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(summary + "\n")
    # GitHub keeps at most 10 annotations per check run, so the
    # workflow emits these compact key lines as notices instead of
    # the full summary (full text stays in summary.txt / artifact).
    notices = [lines[0] + " " + lines[1]]  # 10-annotation cap
    for name in names:
        notices.append(f"{LABEL} {name} pp={med[name]['pp']} "
                       f"tg={med[name]['tg']}")
    notices.append(f"{LABEL} ratios_vs_ggml " + " ".join(
        f"{a}_pp={summ['ratios'][f'{a}/ggml_pp']['paired_median']} "
        f"{a}_tg={summ['ratios'][f'{a}/ggml_tg']['paired_median']}"
        for a in names if a != "ggml"))
    notices.append(f"{LABEL} ratios_vs_kvauto " + " ".join(
        f"{a}_pp={summ['ratios'][f'{a}/kvauto_pp']['paired_median']} "
        f"{a}_tg={summ['ratios'][f'{a}/kvauto_tg']['paired_median']}"
        for a in names
        if a not in ("ggml", "kvauto", "v19")) + " " +
        f"kvauto/v19_pp={summ['ratios']['kvauto/v19_pp']['paired_median']} "
        f"kvauto/v19_tg={summ['ratios']['kvauto/v19_tg']['paired_median']}")
    notices.append(lines[-2])
    notices.append(lines[-1])
    with open(os.path.join(args.out, "notices.txt"), "w") as f:
        f.write("\n".join(notices) + "\n")
    md = [f"## s454 bench {LABEL}", "",
          "| arm | pp128 tok/s | decode tok/s |",
          "|---|---|---|"]
    for name in names:
        md.append(f"| {name} | {med[name]['pp']} | {med[name]['tg']} |")
    md += ["", "Paired-median ratios (same session only):", ""]
    for key, e in summ["ratios"].items():
        md.append(f"- {key}: {e['paired_median']}")
    md += ["", f"gen_sha {gen_shas}, Paris "
           f"{[v['paris'] for v in verify]}, ggml backend {backends}, "
           f"gates {'PASS' if not gates else gates}.",
           f"CPU {meta['cpu']['model']}, loadavg "
           f"{meta['loadavg_start']} -> {meta['loadavg_end']}."]
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    return 4 if gates else 0


if __name__ == "__main__":
    sys.exit(main())
