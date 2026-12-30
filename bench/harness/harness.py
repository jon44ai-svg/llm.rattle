#!/usr/bin/env python3
"""bench-harness 1.0.0 — interleaved A/B benchmark harness. Stdlib only.

Manifest in (bench-manifest/1 JSON), result out (bench-result/1 JSON
embedding the manifest + environment + raw per-round values, so a result
file alone is enough to reproduce the run). Successor to
bench_interleaved.py (kept as a thin compatibility shim; its CLI surface
--config/--machine/--variant/... is accepted here too and translated to
a manifest). Methodology:

- Interleaved round-robin order (never all-A-then-all-B), rotated per
  round; warmup discarded.
- Paired per-round ratios vs baseline are the headline, not means.
- A/A control: baseline duplicated as its own variant; if its paired
  median deviates from 1.0 beyond tolerance the verdict is inconclusive.
- Identity gates (identity hash / expected output) checked every run
  BEFORE any speed verdict; identity failure => no pass, ratios kept.
- Bracketed machine+thread label required; cross-machine ratios refused.
- Host CPU slug stamped into the result label: the manifest declares
  place+threads ("[VM t1]"), the result label is "[VM EPYC-9D64 t1]".
  A place label alone hides host changes (a VM can migrate to a
  different host CPU under one label and silently break parity), so
  cross-host comparisons are refused, legacy results with no recorded
  host are unknown-host (never silently equal), a manifest expect_host
  mismatch refuses to run, and a host changing mid-run downgrades
  verdicts to "inconclusive-host-change".
- Pre-registered hypotheses file (## Hypotheses) required before running.
- Promotion thresholds produce a verdict only; promotion is a human call.
- Parity bands: manifest `parity_bands` register a paired-ratio
  centre±tolerance for a target pair + metric, host-scoped (a band
  measured on one host never applies on another: not-applicable-host).
  Verdicts parity-pass/parity-fail, gated by identity and A/A.
- Pin verification: a full-binary sha256 can be build-path-dependent
  (an embedded absolute source path changes it without changing code),
  so pins may record source sha + canonical build path + .text section
  hash. Each arm is classified exact / path-only / code-mismatch /
  source-mismatch / missing-binary / unverifiable before running;
  code/source mismatch blocks verdicts, path-only does not.

Adapters are parse presets for external commands, never imports of the
system under test: generic (command + regex), tokps (tok/s line +
identity-hash line; "rattle-engine" is a kept alias), ggml / llama-bench
(llama-bench table row). Command strings may use {pp} {tg} {depth}
{threads} {shape} placeholders per shape, plus manifest vars.

Usage:
    python3 scripts/bench_harness.py path/to/manifest.json --out result.json
    python3 scripts/bench_harness.py path/to/manifest.json --check
    python3 scripts/bench_harness.py --config bench.json   # legacy form

Exit 0 = every candidate verdict pass/info (and parity pass or
not-applicable-host); 1 = run failure or non-pass verdict;
2 = manifest/rule error. Full guide: docs/bench-harness.md.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, re, shlex, statistics, struct, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

VERSION = "1.0.0"
__version__ = VERSION
MANIFEST_SCHEMA = "bench-manifest/1"
RESULT_SCHEMA = "bench-result/1"
DEFAULT_REGEX = r"(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
GEN_SHA_REGEX = r"gen_sha[:= ]+(?P<gen_sha>[0-9a-fA-F]+)"
_TOKPS = {"parse_regex": r"(?:tok/s|t/s)[:= ]+(?P<value>[0-9]+(?:\.[0-9]+)?)",
          "gen_sha_regex": GEN_SHA_REGEX}
_GGML = {"parse_regex": r"\|\s*(?P<value>[0-9]+(?:\.[0-9]+)?)\s*±",
         "gen_sha_regex": None}
ADAPTERS = {
    "generic": {"parse_regex": DEFAULT_REGEX, "gen_sha_regex": None},
    # engines that print a tok/s line and a gen_sha identity line
    "tokps": _TOKPS,
    "rattle-engine": _TOKPS,  # alias kept for existing manifests
    # llama-bench table: "| ... | pp128 | 123.45 ± 1.23 |"
    "ggml": _GGML,
    "llama-bench": _GGML,
}

class BenchError(Exception): """Config/usage error (exit 2)."""
class RunError(Exception): """A target run failed (exit 1)."""

def validate_machine(machine):
    if not machine or not re.fullmatch(r"\[.+\]", str(machine).strip()):
        raise BenchError("bracketed machine label (machine+threads) required, e.g. '[VM t1]'; unlabelled numbers are not comparable")
    return str(machine).strip()

def host_cpu():
    """Raw host CPU model string from /proc/cpuinfo, or None."""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"): return line.split(":", 1)[1].strip()
    except OSError: pass
    return None

def host_slug(cpu):
    """Short host token for labels: 'AMD EPYC 9D64 88-Core...' -> 'EPYC-9D64',
    'Intel(R) Xeon(R) Platinum 6975P-C...' -> 'Xeon-6975P-C'. None if unknown."""
    if not cpu: return None
    m = re.search(r"\b(EPYC|Xeon|Ryzen|Core|Graviton|Ampere)\b(.*)", cpu)
    if m:  # first digit-bearing token after the family (skips "(R) Platinum")
        for tok in re.split(r"[^A-Za-z0-9-]+", m.group(2)):
            if any(c.isdigit() for c in tok): return f"{m.group(1)}-{tok}"
    toks = [t for t in re.split(r"[^A-Za-z0-9]+", cpu) if t and t not in ("Processor", "CPU")]
    return "-".join(toks[:2]) if toks else None

def machine_label(machine, cpu):
    """Stamp host slug into a place+thread label: '[VM t1]' + EPYC 9D64
    -> '[VM EPYC-9D64 t1]'. Unknown host -> '[VM host-unknown t1]' (explicit,
    never silently equal to a known host). Already-stamped label unchanged."""
    slug = host_slug(cpu) or "host-unknown"
    inner = validate_machine(machine)[1:-1].split()
    if slug in inner: return "[" + " ".join(inner) + "]"
    # drop a stale host token if the manifest pre-stamped a different one;
    # run_manifest refuses that case via expect_host before we get here
    if inner and re.fullmatch(r"t\d+", inner[-1]):
        inner = inner[:-1] + [slug, inner[-1]]
    else:
        inner = inner + [slug]
    return "[" + " ".join(inner) + "]"

def _label_parts(result):
    """(place+thread base label, host slug or None) for a result dict.
    Host comes from environment.host/cpu, else a host token in the label;
    legacy results with neither are unknown-host (None)."""
    label = str(result.get("machine") or "")
    inner = label[1:-1].split() if label.startswith("[") and label.endswith("]") else label.split()
    env = result.get("environment") or {}
    slug = env.get("host") or host_slug(env.get("cpu"))
    if slug == "host-unknown": slug = None
    base = [t for t in inner if t != slug and t != "host-unknown"]
    if slug is None:  # label may carry the slug with no environment
        for t in inner:
            if re.fullmatch(r"(EPYC|Xeon|Ryzen|Core|Graviton|Ampere)-[A-Za-z0-9-]+", t):
                slug = t; base = [x for x in inner if x != t]; break
    return "[" + " ".join(base) + "]", slug

def check_hypotheses(path, no_hypotheses=False):
    if no_hypotheses:
        return None
    if not path:
        raise BenchError("pre-register hypotheses: manifest must name a hypotheses file with a '## Hypotheses' heading, or explicitly opt out (allow_no_hypotheses / legacy --no-hypotheses)")
    try: text = Path(path).read_text(encoding="utf-8")
    except OSError as e: raise BenchError(f"hypotheses file unreadable: {e}")
    if "## Hypotheses" not in text:
        raise BenchError(f"{path} has no '## Hypotheses' heading")
    return path

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def elf_text_sha256(path):
    """(sha256, size) of the ELF .text section, or None if not ELF /
    no .text. .text is the code identity: unlike the full-binary hash
    it does not change with an absolute source path embedded in
    .rodata (e.g. panic strings). Stdlib ELF32/64, either endian."""
    try: data = Path(path).read_bytes()
    except OSError: return None
    if len(data) < 64 or data[:4] != b"\x7fELF": return None
    is64, little = data[4] == 2, data[5] != 2
    en = "<" if little else ">"
    try:
        if is64:
            shoff, = struct.unpack_from(en + "Q", data, 0x28)
            shentsize, shnum, shstrndx = struct.unpack_from(en + "HHH", data, 0x3A)
            def sh(i):
                off = shoff + i * shentsize
                name, = struct.unpack_from(en + "I", data, off)
                addr_off, size = struct.unpack_from(en + "QQ", data, off + 0x18)
                return name, addr_off, size
        else:
            shoff, = struct.unpack_from(en + "I", data, 0x20)
            shentsize, shnum, shstrndx = struct.unpack_from(en + "HHH", data, 0x2E)
            def sh(i):
                off = shoff + i * shentsize
                name, = struct.unpack_from(en + "I", data, off)
                addr_off, size = struct.unpack_from(en + "II", data, off + 0x10)
                return name, addr_off, size
        if not shoff or not shnum or shstrndx >= shnum: return None
        _, stroff, strsize = sh(shstrndx)
        strs = data[stroff:stroff + strsize]
        for i in range(shnum):
            name_off, off, size = sh(i)
            end = strs.find(b"\0", name_off)
            if strs[name_off:end] == b".text":
                return hashlib.sha256(data[off:off + size]).hexdigest(), size
    except (struct.error, IndexError): return None
    return None

def verify_pins(target):
    """Classify a target's binary/source against its pins.
    Classes: exact (full sha matches), path-only (full sha differs,
    .text matches: embedded build path only), code-mismatch (.text
    differs), source-mismatch (in-tree source differs from pin),
    missing-binary, unverifiable (no binary/text pin to check)."""
    pins = target.get("pins") or {}
    binary = target.get("binary")
    out = {"binary": binary, "class": "unverifiable"}
    src_file, src_pin = pins.get("source_file"), pins.get("source_sha256")
    if src_file and src_pin:
        try:
            out["source_sha256"] = _sha256_file(src_file)
            out["source_ok"] = out["source_sha256"] == src_pin
        except OSError:
            out["source_ok"] = None  # source not in this checkout; recorded
    if not binary: return out
    if not Path(binary).is_file():
        out["class"] = "missing-binary"; return out
    out["bin_sha256"] = _sha256_file(binary)
    text = elf_text_sha256(binary)
    if text: out["text_sha256"], out["text_size"] = text
    bin_pin = pins.get("bin_sha256_canonical") or pins.get("bin_sha256")
    text_pin = pins.get("text_sha256")
    if out.get("source_ok") is False: out["class"] = "source-mismatch"
    elif text_pin and (not text or text[0] != text_pin): out["class"] = "code-mismatch"
    elif bin_pin and out["bin_sha256"] == bin_pin: out["class"] = "exact"
    elif text_pin and text and text[0] == text_pin: out["class"] = "path-only"
    elif bin_pin: out["class"] = "code-mismatch"  # legacy full-sha pin only
    return out

def _compile(pat, what):
    try: c = re.compile(pat)
    except re.error as e: raise BenchError(f"bad {what} regex: {e}")
    return c

def normalize_manifest(raw):
    if not isinstance(raw, dict): raise BenchError("manifest must be a JSON object")
    if raw.get("schema") != MANIFEST_SCHEMA:
        raise BenchError(f"manifest schema must be {MANIFEST_SCHEMA!r}")
    m = dict(raw)
    vars_ = dict(m.get("vars") or {})
    m["vars"] = vars_
    def sub(v):
        return v.format(**vars_) if isinstance(v, str) and "{" in v else v
    m["machine"] = validate_machine(sub(m.get("machine") or m.get("label_machine")))
    m["expect_host"] = sub(m["expect_host"]) if m.get("expect_host") else None
    m["allow_no_hypotheses"] = bool(m.get("allow_no_hypotheses"))
    m["hypotheses"] = check_hypotheses(sub(m.get("hypotheses")),
                                       m["allow_no_hypotheses"] and not m.get("hypotheses"))
    # Explicit, recorded opt-outs (legacy CLI translation sets both False;
    # strict manifests leave them at the defaults).
    m["aa_control"] = bool(m.get("aa_control", True))
    m["rotate_rounds"] = bool(m.get("rotate_rounds", True))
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
        binary = sub(t["binary"]) if t.get("binary") else None
        targets.append({"name": name, "adapter": adapter, "command": cmd,
                        "binary": binary,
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
    bands = []
    for b in m.get("parity_bands") or []:
        num, den = b.get("numerator"), b.get("denominator")
        if num not in seen or den not in seen or num == den:
            raise BenchError(f"parity band pair must be two distinct targets: {b!r}")
        if not b.get("metric") and not b.get("shape"):
            raise BenchError(f"parity band needs metric or shape: {b!r}")
        centre, tol = float(b.get("centre", 0)), float(b.get("tolerance", 0))
        if centre <= 0 or tol <= 0:
            raise BenchError(f"parity band centre/tolerance must be > 0: {b!r}")
        bands.append({"numerator": num, "denominator": den,
                      "metric": b.get("metric"), "shape": b.get("shape"),
                      "centre": centre, "tolerance": tol,
                      "host": sub(b["host"]) if b.get("host") else None,
                      "provenance": b.get("provenance")})
    m["parity_bands"] = bands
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
            "ggml_pp": shape.get("ggml_pp", shape.get("pp", "")),
            "depth": shape.get("depth", 0), "threads": shape.get("threads", ""),
            "shape": shape["name"], "ids": ids, "metric": shape.get("metric", ""),
            **(vars or {})}
    out = []
    for part in target["command"]:
        # a lone "{name}" element whose var is a list splices (e.g. extra CLI args)
        if re.fullmatch(r"\{[A-Za-z0-9_]+\}", part) and isinstance(vals.get(part[1:-1]), list):
            out.extend(str(x) for x in vals[part[1:-1]]); continue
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

RAW_DIR = None  # set by CLI --raw-dir; per-run raw output evidence
_raw_seq = [0]
def _save_raw(name, cmd, out):
    if not RAW_DIR: return
    _raw_seq[0] += 1
    Path(RAW_DIR).mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    (Path(RAW_DIR) / f"{_raw_seq[0]:04d}_{safe}.txt").write_text(
        "$ " + " ".join("<ids>" if len(c) > 200 else c for c in cmd) + "\n" + out,
        encoding="utf-8")

def run_once(target, shape, timeout, vars=None):
    cmd = render_command(target, shape, vars)
    t0 = time.time()
    out = _exec(cmd, timeout, target["name"])
    wall = round(time.time() - t0, 2)
    _save_raw(f"{shape['name']}_{target['name']}", cmd, out)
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
    load1 = None
    try: load1 = float(Path("/proc/loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError): pass
    return {"value": value, "gen_sha": gen_sha, "identity_problems": problems,
            "wall_s": wall, "loadavg1": load1}

def environment(machine, cpu=None):
    if cpu is None: cpu = host_cpu()
    return {"machine": machine, "label": machine_label(machine, cpu),
            "host": host_slug(cpu), "cpu": cpu, "os": platform.platform(),
            "python": platform.python_version(),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

def run_manifest(manifest, runner=None):
    m = normalize_manifest(manifest)
    cpu_before = host_cpu(); slug_before = host_slug(cpu_before)
    if m.get("expect_host") and slug_before != m["expect_host"]:
        raise BenchError(f"host mismatch: manifest expect_host={m['expect_host']} "
                         f"but detected host={slug_before or 'unknown'} ({cpu_before}); "
                         "refusing to run a baseline on the wrong host")
    if runner is None:
        vars = m.get("vars") or {}
        runner = lambda t, s, to: run_once(t, s, to, vars)
    pin_verification = {t["name"]: verify_pins(t) for t in m["targets"]}
    pins_ok = all(v["class"] not in ("code-mismatch", "source-mismatch")
                  for v in pin_verification.values())
    base = next(t for t in m["targets"] if t["name"] == m["baseline"])
    # A/A control = baseline duplicated; interleaved with everything else
    variants = m["targets"] + ([{**base, "name": base["name"] + "__aa"}]
                               if m["aa_control"] else [])
    verify_out = {}
    for t in m["targets"]:
        if t.get("verify_command"):
            vcmd = render_command({"name": t["name"], "command": t["verify_command"]},
                                  {"name": "verify"}, m.get("vars") or {})
            out = _exec(vcmd, m["timeout_s"], t["name"] + ":verify")
            _save_raw(f"verify_{t['name']}", vcmd, out)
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
            k = rnd % len(variants) if m["rotate_rounds"] else 0
            rotated = variants[k:] + variants[:k]
            for v in rotated:
                runs[v["name"]].append(runner(v, shape, m["timeout_s"])); order.append(v["name"])
        per = {}
        for v in variants:
            vals = [r["value"] for r in runs[v["name"]]]
            entry = summarize(vals)
            entry["gen_shas"] = sorted({r["gen_sha"] for r in runs[v["name"]] if r["gen_sha"]})
            entry["identity_problems"] = sorted({p for r in runs[v["name"]] for p in r["identity_problems"]})
            entry["rounds_detail"] = runs[v["name"]]  # per-round value/gen_sha/wall/load
            if v["name"] != m["baseline"]:
                entry["paired_vs_baseline"] = paired_ratios(
                    [r["value"] for r in runs[m["baseline"]]], vals)
            per[v["name"]] = entry
        identity_ok = pins_ok \
            and all(not per[v["name"]]["identity_problems"] for v in m["targets"]) \
            and all(not v["identity_problems"] for v in verify_out.values())
        if (m.get("identity") or {}).get("require_equal_gen_sha"):
            # only targets that declare an identity hash (some arms have none)
            decl = [v for v in m["targets"] if v["identity"].get("require_gen_sha")
                    or v["identity"].get("expect_gen_sha")
                    or v["identity"].get("expect_gen_sha_shapes")]
            shas = {tuple(per[v["name"]]["gen_shas"]) for v in decl}
            identity_ok = identity_ok and len(shas) == 1 and all(shas)
        aa = (per[base["name"] + "__aa"]["paired_vs_baseline"]["median_ratio"]
              if m["aa_control"] else None)
        aa_ok = aa is None or abs(aa - 1.0) <= m["promotion"]["aa_tolerance"]
        verdicts = {}
        for v in m["targets"]:
            if v["name"] == m["baseline"]: continue
            ratio = per[v["name"]]["paired_vs_baseline"]["median_ratio"]
            need = shape.get("min_median_ratio", m["promotion"]["min_median_ratio"])
            if not identity_ok: verdict = "identity-fail"
            elif not v.get("gate", True): verdict = "info"
            elif not aa_ok: verdict = "inconclusive-aa"
            elif need is not None and ratio < need: verdict = "below-gate"
            else: verdict = "pass"
            verdicts[v["name"]] = {"median_ratio": ratio, "min_median_ratio": need, "verdict": verdict}
        parity = []
        for b in m["parity_bands"]:
            if b["shape"] and b["shape"] != shape["name"]: continue
            if b["metric"] and b["metric"] != shape.get("metric"): continue
            ratio = paired_ratios(
                [r["value"] for r in runs[b["denominator"]]],
                [r["value"] for r in runs[b["numerator"]]])["median_ratio"]
            if not identity_ok: pv = "identity-fail"
            elif b["host"] and slug_before != b["host"]: pv = "not-applicable-host"
            elif not aa_ok: pv = "inconclusive-aa"
            elif abs(ratio - b["centre"]) <= b["tolerance"]: pv = "parity-pass"
            else: pv = "parity-fail"
            parity.append({**b, "median_ratio": ratio, "verdict": pv})
        shapes_out[shape["name"]] = {"shape": shape, "order": order, "targets": per,
            "identity_ok": identity_ok, "aa_median_ratio": aa, "aa_ok": aa_ok,
            "verdicts": verdicts, "parity": parity}
    cpu_after = host_cpu(); slug_after = host_slug(cpu_after)
    host_changed = slug_before != slug_after
    if host_changed:  # ratios across a host migration are not a verdict
        for s in shapes_out.values():
            for v in s["verdicts"].values():
                if v["verdict"] != "identity-fail":
                    v["verdict"] = "inconclusive-host-change"
            for p in s["parity"]:
                if p["verdict"] not in ("identity-fail", "not-applicable-host"):
                    p["verdict"] = "inconclusive-host-change"
    env = environment(m["machine"], cpu_before)
    env["host_after"] = slug_after; env["host_changed"] = host_changed
    return {"schema": RESULT_SCHEMA, "harness_version": VERSION,
            "name": m.get("name"), "machine": env["label"],
            "machine_base": m["machine"], "host": slug_before,
            "baseline": m["baseline"], "manifest": m, "environment": env,
            "pin_verification": pin_verification,
            "verify": verify_out, "shapes": shapes_out}

def compare_results(a, b):
    """Cross-machine and cross-host ratios are refused, always.
    Legacy results with no recorded host are unknown-host: refused
    explicitly, never silently treated as the same host."""
    base_a, host_a = _label_parts(a); base_b, host_b = _label_parts(b)
    if base_a != base_b:
        raise BenchError(f"cross-machine comparison refused: {a.get('machine')} vs {b.get('machine')}")
    if host_a is None or host_b is None:
        raise BenchError(f"unknown-host comparison refused (legacy result without "
                         f"recorded host CPU): {a.get('machine')} host={host_a} vs "
                         f"{b.get('machine')} host={host_b}; re-baseline on a known host")
    if host_a != host_b:
        raise BenchError(f"inconclusive-host-change: cross-host comparison refused: "
                         f"{base_a} host {host_a} vs {host_b}; re-baseline on one host")
    return True

def format_summary(result):
    lines = [f"{result['name']} {result['machine']} baseline={result['baseline']}"]
    for sname, s in result["shapes"].items():
        aa = s["aa_median_ratio"]
        lines.append(f"[{sname}] identity_ok={s['identity_ok']} "
                     f"A/A={f'{aa:.4f}x' if aa is not None else 'off'} aa_ok={s['aa_ok']}")
        for name, e in s["targets"].items():
            r = e.get("paired_vs_baseline", {}).get("median_ratio")
            lines.append(f"  {name:<24} median={e['median']:.4g} " + (f"paired={r:.4f}x" if r else "(baseline)"))
        for name, v in s["verdicts"].items():
            lines.append(f"  verdict {name}: {v['verdict']} (ratio {v['median_ratio']:.4f}x, gate {v['min_median_ratio']})")
        for p in s.get("parity") or []:
            lines.append(f"  parity {p['numerator']}/{p['denominator']} {p['metric'] or p['shape']}: "
                         f"{p['verdict']} (ratio {p['median_ratio']:.4f}x, band "
                         f"{p['centre']:.4f}±{p['tolerance']:.4f} host={p['host']})")
    for name, v in (result.get("pin_verification") or {}).items():
        if v["class"] != "unverifiable":
            lines.append(f"  pins {name}: {v['class']}")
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

def _manifest_main(argv=None):
    ap = argparse.ArgumentParser(description="bench-harness: manifest in, bench-result/1 out (legacy bench_interleaved flags also accepted).")
    ap.add_argument("manifest"); ap.add_argument("--out"); ap.add_argument("--markdown", action="store_true")
    ap.add_argument("--var", action="append", default=[], metavar="K=V",
                    help="override a manifest var (repeatable); K=@json for a list")
    ap.add_argument("--rounds", type=int, help="override manifest rounds")
    ap.add_argument("--raw-dir", help="write per-run raw output files here")
    ap.add_argument("--summary-md"); ap.add_argument("--summary-txt"); ap.add_argument("--notices")
    ap.add_argument("--exit-on", choices=("verdict", "identity"), default="verdict",
                    help="identity: exit 0 unless identity fails (verdicts still reported); "
                         "preserves workflows whose only hard gate was identity")
    ap.add_argument("--check", action="store_true", help="validate manifest + hypotheses only, run nothing")
    a = ap.parse_args(argv)
    global RAW_DIR; RAW_DIR = a.raw_dir
    try:
        raw = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        raw.setdefault("vars", {})
        for kv in a.var:
            k, _, v = kv.partition("=")
            if not k or not _: raise BenchError(f"--var needs K=V, got {kv!r}")
            raw["vars"][k] = json.loads(v[1:]) if v.startswith("@") else v
        if a.rounds is not None: raw["rounds"] = a.rounds
        if a.check:
            m = normalize_manifest(raw)
            print(f"manifest ok: {m.get('name')} {m['machine']} rounds={m['rounds']} "
                  f"shapes={[s['name'] for s in m['shapes']]} targets={[t['name'] for t in m['targets']]}")
            for b in m["parity_bands"]:
                print(f"parity band {b['numerator']}/{b['denominator']} "
                      f"{b['metric'] or b['shape']}: {b['centre']:.4f}±{b['tolerance']:.4f} "
                      f"host={b['host']}")
            bad = []
            for t in m["targets"]:
                v = verify_pins(t)
                if v["class"] != "unverifiable":
                    print(f"pins {t['name']}: {v['class']}")
                if v["class"] in ("code-mismatch", "source-mismatch"):
                    bad.append(t["name"])
            if bad:
                print(f"error: pin mismatch (code/source) for {bad}", file=sys.stderr)
                return 1
            return 0
        result = run_manifest(raw)
    except BenchError as e: print(f"error: {e}", file=sys.stderr); return 2
    except (RunError, ValueError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr); return 1
    print(format_markdown(result) if a.markdown else format_summary(result))
    if a.out: Path(a.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else: print(json.dumps(result, indent=2))
    if a.summary_md: Path(a.summary_md).write_text(format_markdown(result) + "\n", encoding="utf-8")
    if a.summary_txt: Path(a.summary_txt).write_text(format_summary(result) + "\n", encoding="utf-8")
    if a.notices: Path(a.notices).write_text("\n".join(format_summary(result).splitlines()[:10]) + "\n", encoding="utf-8")
    if a.exit_on == "identity":
        return 0 if all(s["identity_ok"] for s in result["shapes"].values()) else 1
    ok = all(v["verdict"] in ("pass", "info") for s in result["shapes"].values() for v in s["verdicts"].values())
    ok = ok and all(p["verdict"] in ("parity-pass", "not-applicable-host")
                    for s in result["shapes"].values() for p in s.get("parity") or [])
    return 0 if ok else 1

# --- Legacy bench_interleaved compatibility ---------------------------------
# bench_interleaved.py was this harness's predecessor: same interleaving,
# paired ratios, machine-label and hypotheses rules, but a flat config
# (variants, no shapes/pins/identity/A-A). Its CLI and result shape are
# preserved by translating to a manifest and running the core above --
# one implementation, two front doors. The translation explicitly opts
# out of A/A and round rotation so legacy order/result shape is unchanged;
# the opt-outs are recorded in the embedded manifest.

def parse_value(output, pattern):
    """Last (?P<value>...) match in output, as float (legacy helper)."""
    matches = list(re.finditer(pattern, output))
    if not matches:
        raise RunError(f"parse_regex found no match in output: {output[-200:]!r}")
    try:
        return float(matches[-1].group("value"))
    except (IndexError, ValueError) as exc:
        raise RunError(f"parse_regex needs a numeric (?P<value>...) group: {exc}") from exc

def normalize_variants(raw):
    """Validate legacy variant list -> [{name, command, parse_regex}]."""
    if not isinstance(raw, list) or len(raw) < 2:
        raise BenchError("need at least 2 variants to compare")
    variants, seen = [], set()
    for item in raw:
        if not isinstance(item, dict):
            raise BenchError(f"variant must be an object: {item!r}")
        name = str(item.get("name") or "").strip()
        command = item.get("command")
        if isinstance(command, str):
            command = shlex.split(command)
        if not name or name in seen:
            raise BenchError(f"variant names must be unique/non-empty: {name!r}")
        if not isinstance(command, list) or not command or \
                not all(isinstance(c, str) for c in command):
            raise BenchError(f"variant {name!r}: command must be a non-empty list of strings")
        pattern = str(item.get("parse_regex") or DEFAULT_REGEX)
        if "value" not in _compile(pattern, "parse_regex").groupindex:
            raise BenchError(f"variant {name!r}: parse_regex needs a (?P<value>...) named group")
        seen.add(name)
        variants.append({"name": name, "command": command, "parse_regex": pattern})
    return variants

def parse_variant_flag(spec, default_regex):
    name, sep, command = spec.partition("=")
    if not sep or not name.strip() or not command.strip():
        raise BenchError(f"--variant must be NAME=COMMAND, got {spec!r}")
    return {"name": name.strip(), "command": shlex.split(command),
            "parse_regex": default_regex}

def _legacy_manifest(machine, variants, rounds, warmup, timeout, hypotheses):
    return {"schema": MANIFEST_SCHEMA, "name": "legacy-bench-interleaved",
            "machine": machine, "hypotheses": hypotheses,
            "allow_no_hypotheses": hypotheses is None,
            "rounds": rounds, "warmup": warmup, "timeout_s": timeout,
            "aa_control": False, "rotate_rounds": False,
            "shapes": [{"name": "default"}],
            "baseline": variants[0]["name"],
            "targets": [{"name": v["name"], "adapter": "generic",
                         "command": v["command"], "parse_regex": v["parse_regex"]}
                        for v in variants],
            "promotion": {"min_median_ratio": None, "aa_tolerance": 0.02}}

def run_bench(variants, rounds, warmup, timeout, runner=None):
    """Legacy interleaved run -> {values, order}. Core engine, legacy shape.
    runner(variant, timeout) -> float; default executes the command."""
    if runner is None:
        def runner(variant, timeout):
            return parse_value(_exec(variant["command"], timeout, variant["name"]),
                               variant["parse_regex"])
    manifest = _legacy_manifest("[legacy t1]", variants, rounds, warmup, timeout, None)
    def core_runner(target, shape, timeout_s):
        variant = next(v for v in variants if v["name"] == target["name"])
        return {"value": runner(variant, timeout_s), "gen_sha": None,
                "identity_problems": [], "wall_s": None, "loadavg1": None}
    result = run_manifest(manifest, runner=core_runner)
    shape = result["shapes"]["default"]
    return {"values": {v["name"]: shape["targets"][v["name"]]["values"]
                       for v in variants},
            "order": shape["order"]}

def build_result(machine, variants, rounds, warmup, bench, hypotheses):
    """Legacy result dict from a run_bench outcome."""
    baseline = variants[0]["name"]
    per_variant = {}
    for variant in variants:
        entry = summarize(bench["values"][variant["name"]])
        if variant["name"] != baseline:
            entry["paired_vs_baseline"] = paired_ratios(
                bench["values"][baseline], bench["values"][variant["name"]])
        per_variant[variant["name"]] = entry
    return {"machine": machine, "baseline": baseline, "rounds": rounds,
            "warmup": warmup, "hypotheses": hypotheses,
            "order": bench["order"], "variants": per_variant}

def format_table(result):
    lines = [f"machine {result['machine']}  rounds {result['rounds']}  "
             f"warmup {result['warmup']}  baseline {result['baseline']}",
             f"{'variant':<20} {'median':>12} {'min':>12} {'max':>12}  "
             "paired median ratio vs baseline"]
    for name, entry in result["variants"].items():
        ratio = entry.get("paired_vs_baseline", {}).get("median_ratio")
        ratio_text = f"{ratio:.4f}x" if ratio is not None else "(baseline)"
        lines.append(f"{name:<20} {entry['median']:>12.4g} "
                     f"{entry['min']:>12.4g} {entry['max']:>12.4g}  {ratio_text}")
    return "\n".join(lines)

def legacy_main(argv=None, deprecated=False):
    """bench_interleaved CLI surface, translated onto the manifest core."""
    if deprecated:
        print("note: bench_interleaved.py is deprecated; use "
              "scripts/bench_harness.py (same flags accepted, plus "
              "manifests/pins/identity/A-A). See docs/bench-harness.md.",
              file=sys.stderr)
    parser = argparse.ArgumentParser(
        description="Interleaved A/B benchmark (legacy bench_interleaved "
                    "surface; runs on the bench-harness core).")
    parser.add_argument("--config", help="JSON config file (variants form)")
    parser.add_argument("--machine", help="bracketed machine label, e.g. '[VM t1]'")
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--timeout", type=float,
                        help="per-run timeout seconds (default 60)")
    parser.add_argument("--variant", action="append", default=[],
                        metavar="NAME=COMMAND", help="inline variant; repeat per variant")
    parser.add_argument("--parse-regex", default=DEFAULT_REGEX,
                        help="regex with (?P<value>...) for inline variants")
    parser.add_argument("--hypotheses", help="file containing a '## Hypotheses' heading")
    parser.add_argument("--no-hypotheses", action="store_true",
                        help="explicitly run without pre-registered hypotheses")
    parser.add_argument("--json-only", action="store_true")
    parser.add_argument("--table-only", action="store_true")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args(argv)
    if args.version:
        print(f"bench-harness {VERSION}")
        return 0
    try:
        config = {}
        if args.config:
            try:
                config = json.loads(Path(args.config).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise BenchError(f"config unreadable: {exc}") from exc
            if not isinstance(config, dict):
                raise BenchError("config must be a JSON object")
        machine = validate_machine(args.machine or config.get("machine")
                                   or config.get("label_machine"))
        hypotheses = check_hypotheses(args.hypotheses or config.get("hypotheses"),
                                      args.no_hypotheses)
        rounds = args.rounds if args.rounds is not None else int(config.get("rounds", 5))
        warmup = args.warmup if args.warmup is not None else int(config.get("warmup", 1))
        timeout = args.timeout if args.timeout is not None else float(config.get("timeout", 60))
        if rounds < 1 or warmup < 0 or timeout <= 0:
            raise BenchError("rounds >= 1, warmup >= 0, timeout > 0")
        raw = [parse_variant_flag(v, args.parse_regex) for v in args.variant] \
            or config.get("variants") or []
        variants = normalize_variants(raw)
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        manifest = _legacy_manifest(machine, variants, rounds, warmup,
                                    timeout, hypotheses)
        full = run_manifest(manifest)
    except BenchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (RunError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    shape = full["shapes"]["default"]
    bench = {"values": {v["name"]: shape["targets"][v["name"]]["values"]
                        for v in variants},
             "order": shape["order"]}
    result = build_result(machine, variants, rounds, warmup, bench, hypotheses)
    # Additive truth fields; legacy keys above are unchanged. `machine`
    # stays the declared label for compatibility -- quote the stamped one.
    result["machine_host_stamped"] = full["machine"]
    result["host"] = full["host"]
    result["harness_version"] = VERSION
    result["schema"] = RESULT_SCHEMA
    if not args.json_only:
        print(format_table({**result, "machine": full["machine"]}))
    if not args.table_only:
        if not args.json_only:
            print()
        print(json.dumps(result, indent=2))
    return 0

_LEGACY_FLAGS = {"--config", "--machine", "--variant", "--parse-regex",
                 "--hypotheses", "--no-hypotheses", "--warmup", "--timeout",
                 "--json-only", "--table-only"}

def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--version" in argv and not any(not a.startswith("-") for a in argv):
        print(f"bench-harness {VERSION}")
        return 0
    if any(a.split("=")[0] in _LEGACY_FLAGS for a in argv) or \
            (not any(not a.startswith("-") for a in argv)
             and not any(a in ("-h", "--help") for a in argv)):
        return legacy_main(argv)
    return _manifest_main(argv)

if __name__ == "__main__":
    raise SystemExit(main())
