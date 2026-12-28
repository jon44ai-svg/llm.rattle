#!/usr/bin/env python3
"""s648 fair suite [GH Actions t1]: v20 vs residue vs ggml.

Design profile-residue/FAIR-SUITE-s648.md; hypotheses in
bench-s648/README.md pre-registered before dispatch.
Shapes pp128/256/512/1024 gen128, ctx512 depth-matched
decode, longgen pp128 gen512; A/A controls on pp128.
Interleaved rotated rounds, taskset t1, paired ratios.
"""
import argparse, hashlib, json, os, platform, re, statistics
import subprocess, sys, time

PIN_SHA = "6f9867799d6f"
LABEL = "[GH Actions t1]"
SHAPES = [
    # name, ids_len, gen, ggml_p, ggml_n, ggml_d, aa
    ("pp128", 128, 128, 128, 128, 0, True),
    ("pp256", 256, 128, 256, 128, 0, False),
    ("pp512", 512, 128, 512, 128, 0, False),
    ("pp1024", 1024, 128, 1024, 128, 0, False),
    ("ctx512", 512, 128, 0, 128, 512, False),
    ("longgen", 128, 512, 128, 512, 0, False),
]

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def loadavg():
    try: return open("/proc/loadavg").read().split()[:3]
    except OSError: return []

def cpu_info():
    model, flags = None, []
    try:
        t = open("/proc/cpuinfo").read()
        m = re.search(r"model name\s*:\s*(.*)", t)
        model = m.group(1).strip() if m else None
        m = re.search(r"flags\s*:\s*(.*)", t)
        flags = m.group(1).split() if m else []
    except OSError: pass
    keep = [f for f in ("avx2","avx512f","avx512_vnni","avx_vnni",
                        "fma","f16c") if f in flags]
    return {"model": model, "simd": keep,
            "vnni": any(f in flags for f in
                        ("avx512_vnni","avx_vnni")),
            "nproc": os.cpu_count(), "kernel": platform.release()}

def parse_engine(text):
    m = re.search(r"timing prefill_tokens=(\d+) prefill_s=([\d.]+) "
                  r"prefill_tok_s=([\d.]+) decode_steps=(\d+) "
                  r"decode_s=([\d.]+) decode_tok_s=([\d.]+)", text)
    gen = [ln.split()[2] for ln in text.splitlines()
           if ln.startswith("gen ") and len(ln.split()) > 2]
    vn = re.search(r"vnni mode=\S+ decode=(\S+) prefill=(\S+)", text)
    rss = re.search(r"hwm_kb=(\d+)", text)
    return {"pp": float(m.group(3)) if m else None,
            "tg": float(m.group(6)) if m else None,
            "gen_sha": hashlib.sha256(",".join(gen).encode())
                       .hexdigest()[:12],
            "gen_n": len(gen), "paris": "Paris" in text,
            "dispatch": (f"decode={vn.group(1)} "
                         f"prefill={vn.group(2)}") if vn else None,
            "hwm_kb": int(rss.group(1)) if rss else None}

def parse_ggml(text, p, n):
    pp = re.search(r"\|\s*pp%d\s*\|\s*([\d.]+)\s*±" % p, text) if p else None
    tg = re.search(r"\|\s*tg%d(?: @ d\d+)?\s*\|\s*([\d.]+)\s*±" % n, text)
    be = re.search(r"loaded CPU backend from (\S+)", text)
    bd = re.search(r"build: (\S+ \(\d+\))", text)
    return {"pp": float(pp.group(1)) if pp else None,
            "tg": float(tg.group(1)) if tg else None,
            "backend": os.path.basename(be.group(1)) if be else None,
            "build": bd.group(1) if bd else None}

def paired(results, shape, a, b, metric, rounds):
    out = []
    for i in range(1, rounds + 1):
        va = next((r[metric] for r in results if r["shape"] == shape
                   and r["name"] == a and r["round"] == i), None)
        vb = next((r[metric] for r in results if r["shape"] == shape
                   and r["name"] == b and r["round"] == i), None)
        if va and vb: out.append(round(va / vb, 4))
    return {"paired": out,
            "paired_median": round(statistics.median(out), 4)
                             if out else None,
            "range": [min(out), max(out)] if out else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ids-dir", required=True,
                    help="dir with ids_pp128/256/512/1024.txt")
    ap.add_argument("--v20", required=True)
    ap.add_argument("--residue", required=True)
    ap.add_argument("--llama-bench", required=True)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--cpu", default="0")
    ap.add_argument("--out", default="bench-out")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        e = parse_engine("timing prefill_tokens=128 prefill_s=2.0 "
            "prefill_tok_s=64.0 decode_steps=128 decode_s=4.0 "
            "decode_tok_s=32.0\ngen 0 123 x\ngen 1 456 y\n"
            "vnni mode=auto decode=vnni prefill=vnni tensors=1\n")
        assert e["pp"] == 64.0 and e["tg"] == 32.0 and e["gen_n"] == 2
        g = parse_ggml("| pp128 | 100.0 ± 1 |\n| tg128 | 40.0 ± 1 |",
                       128, 128)
        assert g["pp"] == 100.0 and g["tg"] == 40.0
        g2 = parse_ggml("| tg128 @ d512 | 38.0 ± 1 |", 0, 128)
        assert g2["pp"] is None and g2["tg"] == 38.0
        print("self-test PASS"); return 0

    ids = {}
    for n in (128, 256, 512, 1024):
        ids[n] = open(os.path.join(
            args.ids_dir, f"ids_pp{n}.txt")).read().split()
        assert len(ids[n]) == n, (n, len(ids[n]))
    assert ids[256][:128] == ids[128] and ids[512][:256] == ids[256] \
        and ids[1024][:512] == ids[512], "ids not prefix-extended"
    os.makedirs(args.out, exist_ok=True)
    engines = {"v20": args.v20, "residue": args.residue}
    meta = {"label": LABEL, "cpu": cpu_info(), "pinned_cpu": args.cpu,
            "rounds": args.rounds, "model_sha256": sha256(args.model),
            "bin_sha256": {k: sha256(v) for k, v in
                           list(engines.items()) +
                           [("ggml", args.llama_bench)]},
            "loadavg_start": loadavg(),
            "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                       time.gmtime())}
    print(json.dumps(meta), flush=True)

    def run(tag, cmd, parse):
        path = os.path.join(args.out, f"run_{tag}.txt")
        before, t0 = loadavg(), time.time()
        with open(path, "w") as f:
            f.write("$ taskset -c %s %s\n" % (args.cpu, " ".join(
                "<ids>" if len(c) > 200 else c for c in cmd)))
            f.flush()
            rc = subprocess.run(["taskset", "-c", args.cpu] + cmd,
                                stdout=f,
                                stderr=subprocess.STDOUT).returncode
        r = parse(open(path).read())
        r.update(tag=tag, rc=rc, wall_s=round(time.time() - t0, 2),
                 load_before=before, load_after=loadavg())
        print(json.dumps(r), flush=True)
        return r

    gates, verify = [], []
    for name, exe in engines.items():
        r = run(f"verify_{name}_paris",
                [exe, args.model, "--prompt",
                 "What is the capital of France?", "--gen", "32",
                 "--vnni", "auto"], parse_engine)
        r["name"] = name; verify.append(r)
        if r["rc"] != 0 or not r["paris"]:
            gates.append(f"{name} Paris gate rc={r['rc']}")

    results = []
    for shape, ilen, gen, gp, gn, gd, aa in SHAPES:
        csv = ",".join(ids[ilen])
        cmds = {name: [exe, args.model, "--ids", csv, "--gen",
                       str(gen), "--vnni", "auto"]
                for name, exe in engines.items()}
        cmds["ggml"] = [args.llama_bench, "-m", args.model,
                        "-p", str(gp), "-n", str(gn), "-d", str(gd),
                        "-r", "1", "-t", "1", "-ngl", "0"]
        if aa:
            cmds["v20aa"] = cmds["v20"]; cmds["ggmlaa"] = cmds["ggml"]
        names = list(cmds)
        for i in range(args.rounds):
            order = names[i % len(names):] + names[:i % len(names)]
            for pos, name in enumerate(order, 1):
                parse = (lambda t, gp=gp, gn=gn: parse_ggml(t, gp, gn)) \
                    if name.startswith("ggml") else parse_engine
                r = run(f"{shape}_r{i+1}p{pos}_{name}",
                        cmds[name], parse)
                r.update(name=name, shape=shape, round=i + 1, pos=pos)
                results.append(r)
                if r["rc"] != 0 or r["tg"] is None or \
                        (gp and name != "ggml" and r["pp"] is None):
                    gates.append(f"{shape} {name} r{i+1} rc={r['rc']}")
        # identity per shape: residue gen_sha == v20 per round
        for i in range(1, args.rounds + 1):
            sh = {r["name"]: r["gen_sha"] for r in results
                  if r["shape"] == shape and r["round"] == i
                  and "gen_sha" in r}
            if sh.get("v20") != sh.get("residue"):
                gates.append(f"{shape} r{i} gen_sha v20={sh.get('v20')}"
                             f" residue={sh.get('residue')}")
            if shape == "pp128" and sh.get("v20") != PIN_SHA:
                gates.append(f"pp128 r{i} gen_sha {sh.get('v20')}"
                             f" != pin {PIN_SHA}")

    meta["loadavg_end"] = loadavg()
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lines, summ = [], {"medians": {}, "ratios": {}}
    lines.append(f"{LABEL} cpu={meta['cpu']['model']} "
                 f"simd={','.join(meta['cpu']['simd'])} "
                 f"vnni={meta['cpu']['vnni']} "
                 f"nproc={meta['cpu']['nproc']} pinned={args.cpu} "
                 f"rounds={args.rounds}")
    lines.append(f"{LABEL} loadavg start={meta['loadavg_start']} "
                 f"end={meta['loadavg_end']}")
    for shape, *_ in SHAPES:
        for name in sorted({r["name"] for r in results
                            if r["shape"] == shape}):
            rs = [r for r in results if r["shape"] == shape
                  and r["name"] == name]
            for metric in ("pp", "tg"):
                vals = [r[metric] for r in rs if r[metric] is not None]
                if not vals: continue
                med = statistics.median(vals)
                summ["medians"][f"{shape}_{name}_{metric}"] = {
                    "vals": vals, "median": med}
                lines.append(f"{LABEL} {shape} {name} {metric}: "
                             f"vals={vals} median={med}")
    pair_specs = []
    for shape, *_ in SHAPES:
        pair_specs += [(shape, "residue", "v20"),
                       (shape, "v20", "ggml"),
                       (shape, "residue", "ggml")]
    pair_specs += [("pp128", "v20aa", "v20"),
                   ("pp128", "ggmlaa", "ggml")]
    for shape, a, b in pair_specs:
        for metric in ("pp", "tg"):
            e = paired(results, shape, a, b, metric, args.rounds)
            if not e["paired"]: continue
            summ["ratios"][f"{shape}_{a}/{b}_{metric}"] = e
            lines.append(f"{LABEL} ratio {shape} {a}/{b} {metric}: "
                         f"paired={e['paired']} "
                         f"paired_median={e['paired_median']}")
    disp = sorted({r["dispatch"] for r in results if r.get("dispatch")})
    lines.append(f"{LABEL} dispatch={disp} "
                 f"paris={[v['paris'] for v in verify]}")
    lines.append(f"{LABEL} gates={'PASS' if not gates else gates}")
    summary = "\n".join(lines)
    print(summary, flush=True)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"meta": meta, "verify": verify, "runs": results,
                   "summary": summ, "gates": gates}, f, indent=1)
    open(os.path.join(args.out, "summary.txt"), "w").write(summary + "\n")
    md = [f"## s648 fair suite {LABEL}", "",
          f"CPU {meta['cpu']['model']}, simd "
          f"{','.join(meta['cpu']['simd'])}, vnni={meta['cpu']['vnni']}, "
          f"loadavg {meta['loadavg_start']} -> {meta['loadavg_end']}.",
          "", "| shape/arm | pp tok/s | decode tok/s |", "|---|---|---|"]
    for shape, *_ in SHAPES:
        for name in ("v20", "residue", "ggml", "v20aa", "ggmlaa"):
            pp = summ["medians"].get(f"{shape}_{name}_pp", {})
            tg = summ["medians"].get(f"{shape}_{name}_tg", {})
            if pp or tg:
                md.append(f"| {shape} {name} | {pp.get('median')} | "
                          f"{tg.get('median')} |")
    md += ["", "Paired-median ratios (same session only):", ""]
    md += [f"- {k}: {e['paired_median']}"
           for k, e in summ["ratios"].items()]
    md += ["", f"dispatch {disp}, Paris "
           f"{[v['paris'] for v in verify]}, "
           f"gates {'PASS' if not gates else gates}."]
    open(os.path.join(args.out, "summary.md"), "w").write(
        "\n".join(md) + "\n")
    notices = lines[:2] + [ln for ln in lines if "ratio pp128" in ln] \
        + lines[-2:]
    open(os.path.join(args.out, "notices.txt"), "w").write(
        "\n".join(notices[:10]) + "\n")
    return 4 if gates else 0

if __name__ == "__main__":
    sys.exit(main())
