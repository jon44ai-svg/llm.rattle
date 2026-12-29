#!/usr/bin/env python3
"""Hypotheses gate + run report for .github/workflows/runpod-bench.yml.

CLAUDE.md rule 12: hypotheses are written BEFORE the run and checked
after. Two subcommands:

  check   - before any pod exists: the hypotheses file must exist in the
            checked-out commit, carry a `config:` line that matches the
            workflow inputs, and hold a `## Hypotheses` table with at
            least one row whose metric this report knows. Fails the job
            (no money spent) otherwise.
  report  - after the run: writes report.md = run facts + the
            hypotheses copied verbatim + `## Hypotheses checked` with
            each row's measured value and held/failed/inconclusive. The
            "what it changes" column is left for the person or agent who
            reads the run, as rule 12 asks for a reflection, not a
            script's guess.

Hypotheses file format (see bench-runpod/hypotheses/):

    config: cpu=cpu3c vcpu=8 threads=1,2,4 [dc=EU-RO-1]
    expect_cpu: EPYC 96[0-9]{2}      (optional regex; a mismatch warns)
    ## Hypotheses
    | id | metric | expect | why |
    |---|---|---|---|
    | H1 | ratio_t1_pp | 0.44..0.48 | ... |

expect is `<= x`, `< x`, `>= x`, `> x` or `lo..hi`.
"""
import argparse
import json
import re
import sys

LABEL_FMT = "[{label} t{t}]"


def parse_hyp(path):
    text = open(path).read()
    cfg = re.search(r"^config:\s*(.+)$", text, re.M)
    config = dict(kv.split("=", 1) for kv in cfg.group(1).split()) if cfg else {}
    ec = re.search(r"^expect_cpu:\s*(.+?)\s*$", text, re.M)
    if ec:
        config["expect_cpu"] = ec.group(1)
    m = re.search(r"^## Hypotheses\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    rows = []
    if m:
        for ln in m.group(1).splitlines():
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) >= 4 and re.fullmatch(r"H\d+", cells[0]):
                rows.append({"id": cells[0], "metric": cells[1], "expect": cells[2],
                             "why": " | ".join(cells[3:])})
    return text, config, (m.group(0).strip() if m else ""), rows


def metrics(res):
    out = {}
    secs = res.get("sections", {})
    g = res.get("gates", {})
    out["aa_iqr_max"] = g.get("aa_iqr_max_pct")
    out["preflight_aa_iqr_max"] = g.get("preflight_aa_iqr_max_pct")
    t1sec = secs.get("t1") or secs.get("t1_pp128") or {}
    t1g = (t1sec.get("contenders", {}).get("G")
           or t1sec.get("contenders", {}).get("ggml") or {})
    for name, sec in secs.items():
        m = re.fullmatch(r"t(\d+)(?:_(pp\d+))?", name)
        if not m:
            continue
        t, grp = m.group(1), m.group(2)
        suffix = "" if grp in (None, "pp128") else f"_{grp}"
        for kind in sec.get("aa", {}).values():
            for met, v in kind.items():
                k = f"aa_iqr_t{t}{suffix}_{met}"
                if v.get("iqr_pct") is not None:
                    out[k] = max(out.get(k, 0), v["iqr_pct"])
        for kind, d in sec.get("ratio", {}).items():
            for met, v in d.items():
                out[f"{kind}_t{t}{suffix}_{met}"] = v["median"]
                out[f"{kind}_t{t}{suffix}_{met}_iqr"] = v["iqr_pct"]
                if kind.startswith("stack_over_"):
                    alias = "candidate_over_" + kind[len("stack_over_"):]
                    out[f"{alias}_t{t}{suffix}_{met}"] = v["median"]
                if kind == "rattle_over_ggml":
                    out[f"ratio_t{t}{suffix}_{met}"] = v["median"]
                    out[f"ratio_t{t}{suffix}_{met}_iqr"] = v["iqr_pct"]
        cs = sec.get("contenders", {})
        a_arm = cs.get("A") or cs.get("residue") or {}
        g_arm = cs.get("G") or cs.get("ggml") or {}
        for met in ("pp", "tg"):
            if met in a_arm and not suffix:
                out[f"v17_{met}_t{t}"] = a_arm[met]["median"]
            if met in g_arm and not suffix:
                out[f"ggml_{met}_t{t}"] = g_arm[met]["median"]
                if met in t1g and t1g[met]["median"]:
                    out[f"ggml_scaling_{met}_t{t}"] = round(
                        g_arm[met]["median"] / t1g[met]["median"], 3)
        out.setdefault("collapsed_runs", 0)
        out["collapsed_runs"] += sum(c.get(m, {}).get("collapsed_runs", 0)
                                     for c in cs.values() for m in ("pp", "tg"))
        out["steal_max_pct"] = max(out.get("steal_max_pct", 0),
                                   max((c.get("steal_max_pct", 0) for c in cs.values()),
                                       default=0))
    return out


KNOWN = re.compile(r"(aa_iqr_max|preflight_aa_iqr_max|collapsed_runs|steal_max_pct|"
                   r"aa_iqr_t\d+(_pp512)?_(pp|tg)|ratio_t1(_pp512)?_(pp|tg)(_iqr)?|"
                   r"(stack_over_residue|stack_over_ggml|candidate_over_residue|candidate_over_ggml|rattle_over_ggml)_t1(_pp512)?_(pp|tg)(_iqr)?|"
                   r"v17_(pp|tg)_t1|ggml_(pp|tg)_t\d+|ggml_scaling_(pp|tg)_t\d+)")


def judge(expect, val):
    if val is None:
        return "inconclusive (not measured)"
    e = expect.replace(" ", "")
    m = re.fullmatch(r"([-\d.]+)\.\.([-\d.]+)", e)
    if m:
        ok = float(m.group(1)) <= val <= float(m.group(2))
    else:
        m = re.fullmatch(r"(<=|>=|<|>)([-\d.]+)", e)
        if not m:
            return "inconclusive (expect not machine-readable)"
        x = float(m.group(2))
        ok = {"<=": val <= x, ">=": val >= x, "<": val < x, ">": val > x}[m.group(1)]
    return "held" if ok else "failed"


def cmd_check(a):
    try:
        _, cfg, _, rows = parse_hyp(a.hypotheses)
    except OSError as e:
        sys.exit(f"::error::hypotheses file missing: {e}")
    want = {"cpu": a.cpu, "vcpu": a.vcpu, "threads": a.threads}
    if "dc" in cfg:  # a file that names a data center must get that one
        want["dc"] = a.dc
    bad = {k: (cfg.get(k), v) for k, v in want.items() if cfg.get(k) != v}
    if bad:
        sys.exit(f"::error::{a.hypotheses} config line does not match this run "
                 f"(file vs inputs: {bad}). Write and commit hypotheses for this "
                 "exact config first (CLAUDE.md rule 12).")
    known = [r for r in rows if KNOWN.fullmatch(r["metric"])]
    if not known:
        sys.exit(f"::error::{a.hypotheses} has no `## Hypotheses` row with a known "
                 "metric (see bench-runpod/report.py)")
    print(f"hypotheses ok: {len(rows)} rows ({len(known)} machine-checkable), "
          f"config {cfg}")


def cpu_check(expect, model):
    """Warning text when the pod's CPU is not the one the hypotheses assumed.

    The rattle/ggml ratio moved from 0.46 (EPYC 9655, AVX-512) to 0.565
    (EPYC 7713, AVX2 only) between hosts, so a different CPU makes the
    ratio rows incomparable with the hypotheses and earlier runs.
    """
    if not expect or not model:
        return None
    if re.search(expect, model):
        return None
    return (f"pod CPU '{model}' does not match the hypotheses' expect_cpu "
            f"/{expect}/: ratios are not comparable with runs on the expected CPU")


def fmt(v):
    return "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) and v < 10 else str(v))


def cmd_report(a):
    try:
        res = json.load(open(a.results))
    except (OSError, ValueError) as e:
        res = {"verdict": f"no results.json ({e})", "sections": {}, "gates": {}}
    _, cfg, hyp_block, rows = parse_hyp(a.hypotheses)
    m = metrics(res)
    label = res.get("label", a.label)
    L = []
    L.append(f"# Runpod bench {label} — run {a.run_url}")
    L.append("")
    L.append(f"**Verdict:** {res.get('verdict', 'n/a')}")
    L.append("")
    cpu_warn = cpu_check(cfg.get("expect_cpu"), res.get("machine", {}).get("cpu_model"))
    if cpu_warn:
        print(f"::warning::{cpu_warn}")
        L.append(f"**CPU check:** {cpu_warn}")
        L.append("")
    L.append("Every number is labelled with machine + threads. Absolutes never "
             "compare across pods, hosts or machines; only same-pod paired ratios "
             "transfer (s309 lesson 1).")
    L.append("")
    mc = res.get("machine", {})
    pod = {}
    try:
        pod = json.load(open(a.pod_meta))
    except (OSError, ValueError):
        pass
    L.append("## Run facts")
    L.append("")
    L.append(f"- commit `{res.get('commit', 'n/a')}`; hypotheses `{a.hypotheses}`")
    L.append(f"- pod `{pod.get('pod_id', 'n/a')}` `{pod.get('name', '')}`, "
             f"${pod.get('cost_per_hr', 'n/a')}/hr, dc "
             f"{(pod.get('response') or {}).get('dataCenterId', 'n/a')}")
    L.append(f"- CPU {mc.get('cpu_model', 'n/a')}; cpuset {mc.get('cpuset')}; "
             f"physical cores {mc.get('physical_cores')}; cpu.max {mc.get('cgroup_cpu_max')}")
    L.append(f"- AVX-512F {mc.get('avx512f', 'n/a')}; ggml backend "
             f"{', '.join(res.get('gates', {}).get('ggml_backends') or []) or 'n/a'}")
    L.append(f"- pins {json.dumps(res.get('pins', {}))}")
    b = res.get("build", {})
    L.append(f"- engine.rt sha256 `{b.get('engine_rt_sha256', 'n/a')}`, binary "
             f"`{b.get('engine_bin_sha256', 'n/a')}`, simplify notes {b.get('simplify_notes')}")
    gt = res.get("gates", {})
    L.append(f"- gates: QA Paris {gt.get('qa_paris')} (gen_sha {gt.get('qa_gen_sha')}), "
             f"bench gen_sha {gt.get('bench_gen_sha_set')}, rc!=0 runs "
             f"{gt.get('rc_nonzero_runs')}, A/A IQR max {gt.get('aa_iqr_max_pct')}% "
             f"(gate {gt.get('aa_gate_pct')}%), preflight {gt.get('preflight_aa_iqr_max_pct')}%")
    L.append(f"- started {res.get('started_utc')} finished {res.get('finished_utc')}, "
             f"loadavg start `{mc.get('loadavg_start')}` end `{res.get('machine_loadavg_end')}`")
    L.append("")
    if res.get("sections"):
        L.append("## Throughput, tok/s median (min-max)")
        L.append("")
        L.append("| section | contender | pp128 | tg128 / decode | collapsed | steal max % |")
        L.append("|---|---|---|---|---|---|")
        for name, sec in res["sections"].items():
            t = name[1:].replace("_", " ")
            lab = LABEL_FMT.format(label=label, t=t) + (" SMT" if sec.get("smt") else "")
            for n, c in sec["contenders"].items():
                cell = lambda met: (f"{c[met]['median']} ({c[met]['min']}-{c[met]['max']})"
                                    if met in c else "n/a")
                col = sum(c.get(x, {}).get("collapsed_runs", 0) for x in ("pp", "tg"))
                L.append(f"| {lab} | {n} | {cell('pp')} | {cell('tg')} | {col} | "
                         f"{c.get('steal_max_pct')} |")
        L.append("")
        L.append("## Paired ratios, median / IQR % of median")
        L.append("")
        L.append("| section | pair | pp128 | tg128 / decode |")
        L.append("|---|---|---|---|")
        for name, sec in res["sections"].items():
            lab = LABEL_FMT.format(label=label, t=name[1:].replace("_", " "))
            for kind, d in list(sec.get("aa", {}).items()) + list(sec.get("ratio", {}).items()):
                cell = lambda met: (f"{d[met]['median']} / {d[met]['iqr_pct']}%"
                                    if met in d else "n/a")
                pair = next(iter(d.values()))["pair"]
                L.append(f"| {lab} | {kind} {pair} | {cell('pp')} | {cell('tg')} |")
        L.append("")
        L.append("Decode caveat as in bench-fair5: engine decode runs at ctx 128-254 "
                 "after pp128, llama-bench tg128 at depth 0.")
        L.append("")
    L.append(hyp_block or "## Hypotheses\n\n(none found)")
    L.append("")
    L.append("## Hypotheses checked")
    L.append("")
    L.append("| id | metric | predicted | measured | result | what it changes |")
    L.append("|---|---|---|---|---|---|")
    for r in rows:
        val = m.get(r["metric"])
        L.append(f"| {r['id']} | {r['metric']} | {r['expect']} | {fmt(val)} "
                 f"{LABEL_FMT.format(label=label, t=r['metric'].rsplit('_t', 1)[-1].split('_')[0]) if '_t' in r['metric'] else ''} "
                 f"| {judge(r['expect'], val)} | (to fill in when the run is read) |")
    L.append("")
    L.append("<details><summary>All metrics</summary>\n")
    L.append("```json\n" + json.dumps(m, indent=1, sort_keys=True) + "\n```\n</details>")
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    # Key metrics first: annotations survive when artifact download
    # redirects refuse the PAT helper (slot 2 lesson); truncation
    # must never eat the promotion ratios.
    prio = ["preflight_aa_iqr_max", "aa_iqr_max",
            "stack_over_residue_t1_pp", "stack_over_residue_t1_tg",
            "stack_over_residue_t1_pp512_pp",
            "stack_over_residue_t1_pp512_tg",
            "ratio_t1_pp", "ratio_t1_tg", "stack_over_ggml_t1_pp",
            "stack_over_ggml_t1_tg"]
    keys = [k for k in prio if k in m] + [k for k in sorted(m)
                                          if k not in prio]
    gt = res.get("gates", {})
    notice = (f"verdict={res.get('verdict', 'n/a')} cpu={mc.get('cpu_model', 'n/a')} "
              f"pod={pod.get('pod_id', 'n/a')} cost_hr={pod.get('cost_per_hr', 'n/a')} "
              f"qa_paris={gt.get('qa_paris')} qa_stack_paris={gt.get('qa_stack_paris')} "
              f"gen_sha={gt.get('bench_gen_sha_pp128')} "
              + " ".join(f"{k}={fmt(m[k])}" for k in keys))
    print("::notice title=runpod-bench::" + notice.replace("%", "%25")[:1500])


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--hypotheses", required=True)
    c.add_argument("--cpu", required=True)
    c.add_argument("--vcpu", required=True)
    c.add_argument("--threads", required=True)
    c.add_argument("--dc", default="")
    r = sub.add_parser("report")
    r.add_argument("--hypotheses", required=True)
    r.add_argument("--results", required=True)
    r.add_argument("--pod-meta", default="")
    r.add_argument("--label", default="runpod")
    r.add_argument("--run-url", default="")
    r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"check": cmd_check, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
