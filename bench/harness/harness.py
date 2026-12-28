#!/usr/bin/env python3
"""llm.rattle bench harness (Phase 1, s690). Stdlib only.

Manifest in (bench-manifest/1 JSON), result out (bench-result/1 JSON
embedding the manifest + environment + raw per-round values, so a result
file alone is enough to reproduce). Methodology, converged with
agent-tools scripts/bench_interleaved.py semantics:

- Interleaved round-robin order (never all-A-then-all-B); warmup discarded.
- Paired per-round ratios vs baseline are the headline, not means.
- A/A control: baseline duplicated as its own variant; if its paired median
  deviates from 1.0 beyond tolerance the verdict is "inconclusive".
- Identity gates (gen_sha / expected output) checked every run BEFORE any
  speed verdict; identity failure => no promotion pass, ratios still kept.
- Bracketed machine+thread label required; cross-machine ratios refused.
- Pre-registered hypotheses file (## Hypotheses) required before running.
- Promotion thresholds produce a verdict only; promotion stays Jon's call.

Adapters: generic (command + regex), rattle-engine, ggml. A target is an
external command, never an import of engine internals. Command strings may
use {pp} {tg} {depth} {threads} {shape} placeholders per shape.
"""
from __future__ import annotations
import argparse, hashlib, json, platform, re, shlex, statistics, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

MANIFEST_SCHEMA = "bench-manifest/1"
RESULT_SCHEMA = "bench-result/1"
DEFAULT_REGEX = r"(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
GEN_SHA_REGEX = r"gen_sha[:= ]+(?P<gen_sha>[0-9a-fA-F]+)"
ADAPTERS = {
    "generic": {"parse_regex": DEFAULT_REGEX, "gen_sha_regex": None},
    # rattle engine binaries print tok/s lines and a gen_sha identity line
    "rattle-engine": {"parse_regex": r"(?:tok/s|t/s)[:= ]+(?P<value>[0-9]+(?:\.[0-9]+)?)",
                      "gen_sha_regex": GEN_SHA_REGEX},
    # llama-bench table: "| ... | pp128 | 123.45 ± 1.23 |"
    "ggml": {"parse_regex": r"\|\s*(?P<value>[0-9]+(?:\.[0-9]+)?)\s*±",
             "gen_sha_regex": None},
}

class BenchError(Exception): """Config/usage error (exit 2)."""
class RunError(Exception): """A target run failed (exit 1)."""

def validate_machine(machine):
    if not machine or not re.fullmatch(r"\[.+\]", str(machine).strip()):
        raise BenchError("bracketed machine+thread label required, e.g. '[VM t1]'; unlabelled numbers are not comparable")
    return str(machine).strip()

def check_hypotheses(path):
    if not path:
        raise BenchError("manifest must name a hypotheses file with a '## Hypotheses' heading (pre-register before running)")
    try: text = Path(path).read_text(encoding="utf-8")
    except OSError as e: raise BenchError(f"hypotheses file unreadable: {e}")
    if "## Hypotheses" not in text:
        raise BenchError(f"{path} has no '## Hypotheses' heading")
    return path

def _compile(pat, what):
    try: c = re.compile(pat)
    except re.error as e: raise BenchError(f"bad {what} regex: {e}")
    return c

def normalize_manifest(raw):
    if not isinstance(raw, dict): raise BenchError("manifest must be a JSON object")
    if raw.get("schema") != MANIFEST_SCHEMA:
        raise BenchError(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    m = dict(raw)
    m["machine"] = validate_machine(m.get("machine") or m.get("label_machine"))
    m["hypotheses"] = check_hypotheses(m.get("hypotheses"))
    m["rounds"] = int(m.get("rounds", 5)); m["warmup"] = int(m.get("warmup", 1))
    m["timeout_s"] = float(m.get("timeout_s", 600))
    if m["rounds"] < 1 or m["warmup"] < 0 or m["timeout_s"] <= 0:
        raise BenchError("rounds>=1, warmup>=0, timeout_s>0")
    shapes = m.get("shapes") or [{"name": "default"}]
    seen = set()
    for s in shapes:
        if not s.get("name") or s["name"] in seen: raise BenchError(f"shape names unique/non-empty: {s!r}")
        seen.add(s["name"])
        for k in ("pp", "tg", "depth", "threads"):
            if k in s: s[k] = int(s[k])
    m["shapes"] = shapes
    targets, seen = [], set()
    for t in m.get("targets") or []:
        name = str(t.get("name") or "").strip()
        adapter = t.get("adapter", "generic")
        if adapter not in ADAPTERS: raise BenchError(f"target {name!r}: unknown adapter {adapter!r}")
        if not name or name in seen: raise BenchError(f"target names unique/non-empty: {name!r}")
        seen.add(name)
        cmd = t.get("command")
        if isinstance(cmd, str): cmd = shlex.split(cmd)
        if not isinstance(cmd, list) or not cmd or not all(isinstance(c, str) for c in cmd):
            raise BenchError(f"target {name!r}: command must be non-empty list of strings")
        parse = t.get("parse_regex") or ADAPTERS[adapter]["parse_regex"]
        if "value" not in _compile(parse, "parse").groupindex:
            raise BenchError(f"target {name!r}: parse_regex needs (?P<value>...)")
        by_metric = dict(t.get("parse_regex_by_metric") or {})
        for met, pat in by_metric.items():
            if "value" not in _compile(pat, "parse").groupindex:
                raise BenchError(f"target {name!r}: parse_regex_by_metric[{met!r}] needs (?P<value>...)")
        verify = t.get("verify_command")
        if isinstance(verify, str): verify = shlex.split(verify)
        if verify is not None and (not isinstance(verify, list) or not verify
                or not all(isinstance(c, str) for c in verify)):
            raise BenchError(f"target {name!r}: verify_command must be non-empty list of strings")
        ident = dict(t.get("identity") or {})
        gen_re = ident.get("gen_sha_regex", ADAPTERS[adapter]["gen_sha_regex"])
        if gen_re and "gen_sha" not in _compile(gen_re, "gen_sha").groupindex:
            raise BenchError(f"target {name!r}: gen_sha_regex needs (?P<gen_sha>...)")
        targets.append({"name": name, "adapter": adapter, "command": cmd,
                        "parse_regex": parse, "parse_regex_by_metric": by_metric,
                        "verify_command": verify, "gate": bool(t.get("gate", True)),
                        "pins": dict(t.get("pins") or {}),
                        "identity": {**ident, "gen_sha_regex": gen_re}})
    if len(targets) < 2: raise BenchError("need at least 2 targets (baseline + candidate)")
    m["targets"] = targets
    m["baseline"] = m.get("baseline") or targets[0]["name"]
    if m["baseline"] not in seen: raise BenchError(f"baseline {m['baseline']!r} not a target")
    promo = dict(m.get("promotion") or {})
    promo.setdefault("min_median_ratio", None)
    promo.setdefault("aa_tolerance", 0.02)
    m["promotion"] = promo
    return m

def summarize(values):
    return {"n": len(values), "median": statistics.median(values),
            "min": min(values), "max": max(values), "values": list(values)}

def paired_ratios(baseline, other):
    if len(baseline) != len(other) or not baseline: raise ValueError("paired series non-empty, equal length")
    if any(b == 0 for b in baseline): raise ValueError("baseline contains 0")
    r = [o / b for b, o in zip(baseline, other)]
    return {"ratios": r, "median_ratio": statistics.median(r),
            "min_ratio": min(r), "max_ratio": max(r)}

def render_command(target, shape, vars=None):
    ids = ""
    if shape.get("ids_file"):
        ids = ",".join(Path(shape["ids_file"]).read_text(encoding="utf-8").split())
    vals = {"pp": shape.get("pp", ""), "tg": shape.get("tg", ""),
            "depth": shape.get("depth", 0), "threads": shape.get("threads", ""),
            "shape": shape["name"], "ids": ids, "metric": shape.get("metric", ""),
            **(vars or {})}
    out = []
    for part in target["command"]:
        try: out.append(part.format(**vals))
        except (KeyError, IndexError) as e: raise BenchError(f"target {target['name']!r}: bad placeholder in {part!r}: {e}")
    return out

def _exec(cmd, timeout, name):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired: raise RunError(f"{name}: timed out after {timeout}s")
    except OSError as e: raise RunError(f"{name}: cannot run {cmd[0]!r}: {e}")
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0: raise RunError(f"{name}: exit {p.returncode}: {out[-200:]!r}")
    return out

def _gen_sha(target, out):
    ident = target["identity"]
    if ident.get("gen_sha_from_gen_lines"):
        gen = [ln.split()[2] for ln in out.splitlines()
               if ln.startswith("gen ") and len(ln.split()) > 2]
        return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12] if gen else None
    if ident.get("gen_sha_regex"):
        gm = list(re.finditer(ident["gen_sha_regex"], out))
        return gm[-1].group("gen_sha") if gm else None
    return None

def run_once(target, shape, timeout, vars=None):
    cmd = render_command(target, shape, vars)
    out = _exec(cmd, timeout, target["name"])
    parse = target.get("parse_regex_by_metric", {}).get(shape.get("metric")) or target["parse_regex"]
    matches = list(re.finditer(parse, out))
    if not matches: raise RunError(f"{target['name']}: parse_regex no match: {out[-200:]!r}")
    value = float(matches[-1].group("value"))  # last match wins (bench_interleaved semantics)
    ident = target["identity"]; gen_sha = _gen_sha(target, out)
    problems = []
    expect = (ident.get("expect_gen_sha_shapes") or {}).get(shape["name"], ident.get("expect_gen_sha"))
    if expect and gen_sha != expect:
        problems.append(f"gen_sha {gen_sha!r} != expected {expect!r}")
    if ident.get("require_gen_sha") and not gen_sha:
        problems.append("gen_sha missing")
    if ident.get("output_contains") and not target.get("verify_command") \
            and ident["output_contains"] not in out:  # else checked on verify run
        problems.append(f"output missing {ident['output_contains']!r}")
    return {"value": value, "gen_sha": gen_sha, "identity_problems": problems}

def environment(machine):
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"): cpu = line.split(":", 1)[1].strip(); break
    except OSError: pass
    return {"machine": machine, "cpu": cpu, "os": platform.platform(),
            "python": platform.python_version(),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

def run_manifest(manifest, runner=None):
    m = normalize_manifest(manifest)
    if runner is None:
        vars = m.get("vars") or {}
        runner = lambda t, s, to: run_once(t, s, to, vars)
    base = next(t for t in m["targets"] if t["name"] == m["baseline"])
    # A/A control = baseline duplicated; interleaved with everything else
    variants = m["targets"] + [{**base, "name": base["name"] + "__aa"}]
    verify_out = {}
    for t in m["targets"]:
        if t.get("verify_command"):
            vcmd = [c.format(**(m.get("vars") or {})) for c in t["verify_command"]]
            out = _exec(vcmd, m["timeout_s"], t["name"] + ":verify")
            probs = []
            if t["identity"].get("output_contains") and t["identity"]["output_contains"] not in out:
                probs.append(f"verify output missing {t['identity']['output_contains']!r}")
            verify_out[t["name"]] = {"gen_sha": _gen_sha(t, out), "identity_problems": probs}
    shapes_out = {}
    for shape in m["shapes"]:
        for _ in range(m["warmup"]):
            for v in variants: runner(v, shape, m["timeout_s"])
        runs = {v["name"]: [] for v in variants}; order = []
        for rnd in range(m["rounds"]):
            rotated = variants[rnd % len(variants):] + variants[:rnd % len(variants)]
            for v in rotated:
                runs[v["name"]].append(runner(v, shape, m["timeout_s"])); order.append(v["name"])
        per = {}
        for v in variants:
            vals = [r["value"] for r in runs[v["name"]]]
            entry = summarize(vals)
            entry["gen_shas"] = sorted({r["gen_sha"] for r in runs[v["name"]] if r["gen_sha"]})
            entry["identity_problems"] = sorted({p for r in runs[v["name"]] for p in r["identity_problems"]})
            if v["name"] != m["baseline"]:
                entry["paired_vs_baseline"] = paired_ratios(
                    [r["value"] for r in runs[m["baseline"]]], vals)
            per[v["name"]] = entry
        identity_ok = all(not per[v["name"]]["identity_problems"] for v in m["targets"]) \
            and all(not v["identity_problems"] for v in verify_out.values())
        if (m.get("identity") or {}).get("require_equal_gen_sha"):
            shas = {tuple(per[v["name"]]["gen_shas"]) for v in m["targets"]}
            identity_ok = identity_ok and len(shas) == 1 and all(shas)
        aa = per[base["name"] + "__aa"]["paired_vs_baseline"]["median_ratio"]
        aa_ok = abs(aa - 1.0) <= m["promotion"]["aa_tolerance"]
        verdicts = {}
        for v in m["targets"]:
            if v["name"] == m["baseline"]: continue
            ratio = per[v["name"]]["paired_vs_baseline"]["median_ratio"]
            need = shape.get("min_median_ratio", m["promotion"]["min_median_ratio"])
            if not v.get("gate", True): verdict = "info"
            elif not identity_ok: verdict = "identity-fail"
            elif not aa_ok: verdict = "inconclusive-aa"
            elif need is not None and ratio < need: verdict = "below-gate"
            else: verdict = "pass"
            verdicts[v["name"]] = {"median_ratio": ratio, "min_median_ratio": need, "verdict": verdict}
        shapes_out[shape["name"]] = {"shape": shape, "order": order, "targets": per,
            "identity_ok": identity_ok, "aa_median_ratio": aa, "aa_ok": aa_ok, "verdicts": verdicts}
    return {"schema": RESULT_SCHEMA, "name": m.get("name"), "machine": m["machine"],
            "baseline": m["baseline"], "manifest": m, "environment": environment(m["machine"]),
            "verify": verify_out, "shapes": shapes_out}

def compare_results(a, b):
    """Cross-machine ratios are refused, always."""
    if a.get("machine") != b.get("machine"):
        raise BenchError(f"cross-machine comparison refused: {a.get('machine')} vs {b.get('machine')}")
    return True

def format_summary(result):
    lines = [f"{result['name']} {result['machine']} baseline={result['baseline']}"]
    for sname, s in result["shapes"].items():
        lines.append(f"[{sname}] identity_ok={s['identity_ok']} A/A={s['aa_median_ratio']:.4f}x aa_ok={s['aa_ok']}")
        for name, e in s["targets"].items():
            r = e.get("paired_vs_baseline", {}).get("median_ratio")
            lines.append(f"  {name:<24} median={e['median']:.4g} " + (f"paired={r:.4f}x" if r else "(baseline)"))
        for name, v in s["verdicts"].items():
            lines.append(f"  verdict {name}: {v['verdict']} (ratio {v['median_ratio']:.4f}x, gate {v['min_median_ratio']})")
    return "\n".join(lines)

def format_markdown(result):
    lines = [f"**{result['name']}** {result['machine']} (baseline `{result['baseline']}`)", "",
             "| shape | target | median | paired ratio | verdict |", "|---|---|---:|---:|---|"]
    for sname, s in result["shapes"].items():
        for name, e in s["targets"].items():
            r = e.get("paired_vs_baseline", {}).get("median_ratio")
            v = s["verdicts"].get(name, {}).get("verdict", "—")
            lines.append(f"| {sname} | {name} | {e['median']:.4g} | {f'{r:.4f}x' if r else '—'} | {v} |")
    return "\n".join(lines)

def main(argv=None):
    ap = argparse.ArgumentParser(description="llm.rattle bench harness: manifest in, bench-result/1 out.")
    ap.add_argument("manifest"); ap.add_argument("--out"); ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args(argv)
    try:
        raw = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        result = run_manifest(raw)
    except BenchError as e: print(f"error: {e}", file=sys.stderr); return 2
    except (RunError, ValueError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr); return 1
    print(format_markdown(result) if a.markdown else format_summary(result))
    if a.out: Path(a.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else: print(json.dumps(result, indent=2))
    ok = all(v["verdict"] in ("pass", "info") for s in result["shapes"].values() for v in s["verdicts"].values())
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
