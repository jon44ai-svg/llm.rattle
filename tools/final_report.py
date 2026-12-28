#!/usr/bin/env python3
"""Final-report generator (s102): STATUS + board + bench-fair6/decode2.

Read-only over inputs; emits Markdown to stdout or --out. Numbers are
recomputed from results.json runs[] (medians + per-round paired
ratios), never copied from summary.txt, and always labelled [VM t1].
Missing/malformed inputs become explicit MISSING warnings (no invented
numbers); --strict exits 2 if any warning fired. Refuses to write
STATUS.md or anything under .kanban/.

Usage:
  tools/final_report.py                      # dry-run banner, stdout
  tools/final_report.py --final --out docs/FINAL-REPORT-2026-12-28.md
  tools/final_report.py --self-test
"""
import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import tempfile

STATUSES = ("todo", "doing", "blocked", "done")


def median(vals):
    return statistics.median(vals) if vals else None


def fmt(x, nd=2):
    return "n/a" if x is None else f"{x:.{nd}f}"


def load_board(path, warn):
    if not os.path.exists(path):
        warn.append(f"MISSING board: {path}")
        return {}
    items = {}
    try:
        with open(path) as f:
            for lineno, line in enumerate(f, 1):
                if line.strip():
                    items[json.loads(line)["id"]] = json.loads(line)
    except (json.JSONDecodeError, KeyError) as e:
        warn.append(f"MALFORMED board {path}: {e}")
        return {}
    return items


def load_bench(path, warn):
    if not os.path.exists(path):
        warn.append(f"MISSING bench results: {path}")
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        warn.append(f"MALFORMED bench {path}: {e}")
        return None


def bench_stats(data):
    """Per-arm medians + paired ratios keyed by round. Arms = run names."""
    runs = (data or {}).get("runs", [])
    arms = sorted({r["name"] for r in runs})
    med, by_round = {}, {}
    for arm in arms:
        rs = [r for r in runs if r["name"] == arm]
        med[arm] = (median([r["pp"] for r in rs]),
                    median([r["tg"] for r in rs]), len(rs))
        by_round[arm] = {r["round"]: r for r in rs if "round" in r}
    paired = {}
    for a in arms:
        for b in arms:
            if a >= b:
                continue
            common = sorted(set(by_round[a]) & set(by_round[b]))
            if common:
                paired[(a, b)] = (
                    median([by_round[a][r]["pp"] / by_round[b][r]["pp"]
                            for r in common]),
                    median([by_round[a][r]["tg"] / by_round[b][r]["tg"]
                            for r in common]), len(common))
    shas = sorted({r["gen_sha"] for r in runs if r.get("gen_sha")})
    paris = [v.get("paris") for v in (data or {}).get("verify", [])]
    loads = [float(r["load_before"][0]) for r in runs
             if r.get("load_before")]
    return arms, med, paired, shas, paris, loads


def bench_section(title, data, note):
    lines = [f"### {title}", "", note, ""]
    if data is None:
        return lines + ["_MISSING — see warnings; no numbers quoted._", ""]
    arms, med, paired, shas, paris, loads = bench_stats(data)
    lines += ["| arm | pp128 tok/s [VM t1] | decode tok/s [VM t1] | runs |",
              "|---|---|---|---|"]
    for arm in arms:
        pp, tg, n = med[arm]
        lines.append(f"| {arm} | {fmt(pp)} | {fmt(tg)} | {n} |")
    lines += ["", "Paired per-round median ratios [VM t1]:"]
    for (a, b), (pp, tg, n) in sorted(paired.items()):
        lines.append(f"- {a}/{b}: pp {fmt(pp, 4)}, decode {fmt(tg, 4)} "
                     f"({n} rounds)")
    lines.append(f"- gen_sha (timed runs): "
                 f"{', '.join('`'+s+'`' for s in shas) or 'n/a'}; "
                 f"Paris verify: {paris}")
    if loads:
        caveat = (" — absolutes steal-affected, quote paired ratios"
                  if max(loads) >= 2.0 else " — quiet")
        lines.append(f"- loadavg 1m during runs [VM]: "
                     f"{min(loads):.2f}–{max(loads):.2f}{caveat}")
    meta = data.get("meta") or {}
    if meta:
        lines.append(f"- meta: start {meta.get('start_ist', 'n/a')}, "
                     f"main `{meta.get('main', 'n/a')}`")
    return lines + [""]


def status_excerpt(path, warn, max_sections=2, max_lines=40):
    if not os.path.exists(path):
        warn.append(f"MISSING status: {path}")
        return ["_MISSING STATUS.md._"]
    out, sections = [], 0
    with open(path) as f:
        for line in f:
            if line.startswith("## "):
                sections += 1
                if sections > max_sections:
                    break
            if sections >= 1 and len(out) < max_lines:
                out.append(line.rstrip())
    return out or ["_(no ## sections found)_"]


def git_head(root):
    try:
        return subprocess.run(["git", "-C", root, "rev-parse", "--short",
                               "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def generate(root, final=False, generated_at="unspecified"):
    warn = []
    board = load_board(os.path.join(root, ".kanban/items.jsonl"), warn)
    fair6 = load_bench(os.path.join(root, "bench-fair6/results.json"), warn)
    decode2 = load_bench(os.path.join(root, "archive/bench-decode2/results.json"),
                         warn)
    status = status_excerpt(os.path.join(root, "STATUS.md"), warn)
    counts = collections.Counter(r.get("status") for r in board.values())
    banner = ("FINAL REPORT" if final else
              "DRY-RUN — not the final report; re-run at wrap")
    L = [f"# llm.rattle — {banner}", "",
         f"- Generated: {generated_at}; git HEAD `{git_head(root)}`",
         "- Inputs (read-only): `STATUS.md`, `.kanban/items.jsonl` "
         "(last line per id wins), `bench-fair6/results.json`, "
         "`archive/bench-decode2/results.json` (numbers recomputed from runs).",
         "- Shipped engine: `engine-v19-kvauto`, default `--kv f32`, "
         "gen_sha `6f9867799d6f` (per STATUS.md; verify at wrap).",
         "- North star: Qwen faster than ggml on comparable hardware — "
         "see paired A/C below; not reached unless paired > 1.0.", "",
         "## Benchmarks [VM t1]", ""]
    L += bench_section(
        "bench-fair6 — shipped vs v19 vs ggml b13368",
        fair6, "Qwen3-0.6B Q4_K_M, pp128 + gen128, 5 rounds "
               "Latin-square interleaved. A=kvauto (shipped), "
               "B=engine-v19, C=ggml (tg128 depth-0, engine "
               "handicapped ctx128–254).")
    L += bench_section(
        "archive/bench-decode2 — candidate, NOT shipped",
        decode2, "`engine-v19-kvauto-decode2` vs shipped, pp128 + "
                 "gen128, 5 rounds AB/BA. Promotion is Jon's call; "
                 "this report never auto-promotes.")
    L += ["## Board", "",
          f"- Counts: " + ", ".join(
              f"{s} {counts.get(s, 0)}" for s in STATUSES) +
          f"; total {len(board)} ids. Rule 7: "
          + ("FIRES (todo <= 10, refill to >=100)"
             if counts.get("todo", 0) <= 10 else "no refill (todo > 10)"),
          ""]
    for status_name in ("doing", "blocked"):
        rows = sorted((r for r in board.values()
                       if r.get("status") == status_name),
                      key=lambda r: r.get("n", 0))
        L.append(f"### {status_name} ({len(rows)})")
        L += [f"- {r['id']} ({r.get('owner')}, {r.get('branch') or '-'}): "
              f"{r.get('title')}" for r in rows] or ["- (none)"]
        L.append("")
    done = sorted((r for r in board.values()
                   if r.get("status") == "done"),
                  key=lambda r: r.get("updated") or "", reverse=True)[:15]
    L += ["### most recently updated done (15)", ""]
    L += [f"- {r['id']} ({r.get('updated')}): {r.get('title')}"
          for r in done] or ["- (none)"]
    L += ["", "## STATUS.md (top sections, verbatim)", ""] + status + [
        "", "## Hypotheses", "",
        "Per-experiment `## Hypotheses` / `## Hypotheses checked` live "
        "in each bench/experiment README (CLAUDE rule 12); cite them "
        "here at wrap, do not rewrite them. s102 generator hypotheses: "
        "`docs/archive/final-report-s102/README.md`.",
        "", "## Decisions / next steps (human, fill at wrap)", "",
        "- [ ] Verdict vs north star, in one line, [VM t1] paired ratios.",
        "- [ ] Promotion decision (decode2 / other candidate): Jon's call.",
        "- [ ] Wrap note for next agent + next bench owner/time.",
        "- [ ] Hard gates still in force / lifted (name them).",
        "", "## Warnings", ""]
    L += [f"- ⚠ {w}" for w in warn] or ["- none"]
    return "\n".join(L) + "\n", warn


def guard_out(root, out):
    p = os.path.abspath(out)
    if os.path.basename(p) == "STATUS.md" or \
            os.path.join(root, ".kanban") in p:
        raise SystemExit(f"refusing to write protected path: {out}")


def self_test():
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, ".kanban"))
        os.makedirs(os.path.join(d, "bench-fair6"))
        # archive/bench-decode2 deliberately missing -> MISSING warning (H6)
        with open(os.path.join(d, ".kanban/items.jsonl"), "w") as f:
            f.write('{"id":"s1","n":1,"title":"a","status":"todo",'
                    '"owner":"quill","updated":"2026-01-01"}\n')
            f.write('{"id":"s1","n":1,"title":"a","status":"done",'
                    '"owner":"quill","updated":"2026-01-02"}\n')
        bench = {"runs": [
            {"name": "A", "round": 1, "pp": 10, "tg": 5,
             "gen_sha": "x", "load_before": ["0.5"]},
            {"name": "A", "round": 2, "pp": 20, "tg": 7,
             "gen_sha": "x", "load_before": ["0.6"]},
            {"name": "C", "round": 1, "pp": 20, "tg": 10,
             "load_before": ["0.5"]},
            {"name": "C", "round": 2, "pp": 20, "tg": 10,
             "load_before": ["0.6"]}],
            "verify": [{"paris": True}]}
        with open(os.path.join(d, "bench-fair6/results.json"), "w") as f:
            json.dump(bench, f)
        with open(os.path.join(d, "STATUS.md"), "w") as f:
            f.write("# STATUS\n\n## latest\n- hi\n")
        text, warn = generate(d, generated_at="test")
        assert "done 1" in text and "todo 0" in text, text  # last wins
        assert "| A | 15.00 | 6.00 | 2 |" in text, text     # medians
        assert "A/C: pp 0.7500, decode 0.6000" in text, text  # paired
        assert any("MISSING" in w and "decode2" in w for w in warn), warn
        assert "DRY-RUN" in text
        try:
            guard_out(d, os.path.join(d, "STATUS.md"))
            raise AssertionError("guard failed")
        except SystemExit:
            pass
    print("self-test OK: last-line-wins, medians, paired, MISSING, guard")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--out")
    ap.add_argument("--final", action="store_true",
                    help="drop the DRY-RUN banner (wrap only)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 2 if any input missing/malformed")
    ap.add_argument("--generated-at", default="unspecified")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    text, warn = generate(a.root, final=a.final,
                          generated_at=a.generated_at)
    if a.out:
        guard_out(os.path.abspath(a.root), a.out)
        with open(a.out, "w") as f:
            f.write(text)
        print(f"wrote {a.out} ({len(text)} bytes, {len(warn)} warnings)")
    else:
        sys.stdout.write(text)
    if warn:
        print("warnings: " + "; ".join(warn), file=sys.stderr)
        if a.strict:
            sys.exit(2)


if __name__ == "__main__":
    main()
