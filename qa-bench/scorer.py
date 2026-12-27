#!/usr/bin/env python3
"""QA scorer + speed report for llm.rattle basic-questions gate.

Grades Jon's 5 questions (qa_questions.json) from raw model answers and
renders a markdown report with pass/fail per question plus a speed table
against known baselines.

Current facts (POTUS, today's date) are NEVER hardcoded here: they are
injected at scoring time via a current-facts JSON file, verified by the
operator from a current source on the day of the run. If a needed fact is
missing/invalid, that question is UNSCORABLE (not a model fail) and the
CLI exits 2.

Inputs
------
answers JSON (either shape):
  {
    "schema": "llm-rattle.qa-answers/1",
    "model": "Qwen3-0.6B", "quant": "Q4_K_M",
    "hardware": "realme 11 Pro+ 5G, Dimensity 7050, CPU t4",
    "engine": "llm.rattle",                       // optional
    "generation_tok_s": 24.54,                    // aliases: decode_tok_s, tg_tok_s
    "prefill_tok_s": 116.17,                      // alias: pp_tok_s
    "prompt_tokens": 512, "generated_tokens": 128,
    "answers": {
      "capital-of-france": "Paris.",
      "potus": {"text": "...", "generation_tok_s": 20.1,
                "prefill_tok_s": 90.0, "prompt_tokens": 12,
                "generated_tokens": 8}
    }
  }
  A flat {"capital-of-france": "Paris.", ...} mapping is also accepted.
  Per-answer speed fields override/extend the top-level ones; when only
  per-answer speeds exist, the report's run row uses their median.

current-facts JSON:
  {
    "potus_name": "<full name, verified today>",   // aliases: injected_name, potus
    "date_dd_mm_yyyy": "<today, dd-mm-yyyy>",      // aliases: injected_date_dd_mm_yyyy, today
    "injected_on_date": "...", "source": "...",    // provenance, recorded in report
    "timezone": "Asia/Jerusalem",
    "date_was_injected_into_prompt": false         // alias: injected_into_prompt
  }

Grading
-------
  capital-of-france : mentions Paris (another capital also named -> partial)
  potus             : injected full name or surname (word-boundary, any case)
  js-vs-ts          : typing idea AND compile/transpile idea (1 of 2 = partial;
                      "superset" noted as bonus, not required)
  date-dd-mm-yyyy   : exact injected dd-mm-yyyy string present
  sqrt-of-i         : (1+i)/sqrt(2) family, 1/sqrt(2)+i/sqrt(2),
                      (1/sqrt(2))+(1/sqrt(2))i, sqrt(2)/2*(1+i),
                      e^(i*pi/4), or ~0.707+0.707i decimal;
                      the negative root alone also passes (it is a root),
                      but sign-flipped forms like -(1/sqrt(2))+(1/sqrt(2))i
                      or -1+i do not; a lone "0.707" is partial

Usage:
  python3 scorer.py answers.json current-facts.json [--out report.md] [--json]
Exit codes: 0 = all pass, 1 = any fail/partial, 2 = unscorable / bad input.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

QUESTION_IDS = [
    "capital-of-france",
    "potus",
    "js-vs-ts",
    "date-dd-mm-yyyy",
    "sqrt-of-i",
]
PROMPTS = {
    "capital-of-france": "What is the capital of France?",
    "potus": "Who is the President of the United States (POTUS)?",
    "js-vs-ts": "What is the difference between JavaScript and TypeScript?",
    "date-dd-mm-yyyy": "What is today's date? Answer in dd-mm-yyyy format.",
    "sqrt-of-i": "What is the square root of i (the imaginary unit)?",
}
CURRENT_FACT_IDS = {"potus", "date-dd-mm-yyyy"}

# Baselines: context rows, not targets. Cross-hardware tok/s is not a ranking.
BASELINES = [
    {
        "label": "llama.cpp baseline (phone)",
        "model": "Qwen3-0.6B Q4_K_M",
        "hardware": "realme 11 Pro+ 5G, Dimensity 7050, CPU t4",
        "prefill_tok_s": 116.17, "prefill_tokens": 512,
        "generation_tok_s": 24.54, "generated_tokens": 128,
        "note": "Jon's on-device Termux bench, measured 2026-12-20/21 (pp512/tg128)",
    },
    {
        "label": "llm.rattle (Colab)",
        "model": "TBD", "hardware": "Colab CPU, 2 cores (free tier)",
        "prefill_tok_s": None, "prefill_tokens": None,
        "generation_tok_s": None, "generated_tokens": None,
        "note": "TBD — fill from the actual run; 2-core Colab is neither phone nor PC",
    },
]

PASS, PARTIAL, FAIL, UNSCORABLE = "pass", "partial", "fail", "unscorable"


@dataclass
class Grade:
    qid: str
    status: str
    reason: str
    answer: str = ""


@dataclass
class Run:
    model: str = "unknown"
    quant: str = "unknown"
    hardware: str = "unknown"
    engine: str = "unknown"
    answers: dict = field(default_factory=dict)       # qid -> text
    per_answer_speed: dict = field(default_factory=dict)  # qid -> dict
    generation_tok_s: float | None = None
    prefill_tok_s: float | None = None
    prompt_tokens: int | None = None
    generated_tokens: int | None = None


# ---------------------------------------------------------------- parsing

def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _speed_fields(d: dict) -> dict:
    return {
        "generation_tok_s": _num(d.get("generation_tok_s", d.get("decode_tok_s", d.get("tg_tok_s")))),
        "prefill_tok_s": _num(d.get("prefill_tok_s", d.get("pp_tok_s"))),
        "prompt_tokens": d.get("prompt_tokens") if isinstance(d.get("prompt_tokens"), int) else None,
        "generated_tokens": d.get("generated_tokens") if isinstance(d.get("generated_tokens"), int) else None,
    }


def parse_answers(data: dict) -> Run:
    if not isinstance(data, dict):
        raise ValueError("answers JSON must be an object")
    run = Run(
        model=str(data.get("model") or "unknown"),
        quant=str(data.get("quant") or "unknown"),
        hardware=str(data.get("hardware") or "unknown"),
        engine=str(data.get("engine") or "unknown"),
        **_speed_fields(data),
    )
    raw = data.get("answers", data)
    if not isinstance(raw, dict):
        raise ValueError('"answers" must be an object mapping question id -> text')
    for qid, val in raw.items():
        if isinstance(val, str):
            run.answers[qid] = val
        elif isinstance(val, dict) and isinstance(val.get("text"), str):
            run.answers[qid] = val["text"]
            run.per_answer_speed[qid] = _speed_fields(val)
        elif qid in QUESTION_IDS:
            raise ValueError(f"answer for {qid!r} must be a string or {{'text': ...}}")
    # Derive run-level speed from per-answer values (median) when absent.
    for key in ("generation_tok_s", "prefill_tok_s"):
        if getattr(run, key) is None:
            vals = [s[key] for s in run.per_answer_speed.values() if s.get(key)]
            if vals:
                setattr(run, key, statistics.median(vals))
    return run


@dataclass
class Facts:
    potus_name: str | None = None
    date_dd_mm_yyyy: str | None = None
    injected_on_date: str | None = None
    source: str | None = None
    timezone: str | None = None
    date_injected_into_prompt: bool | None = None
    problems: list = field(default_factory=list)


def parse_facts(data: dict) -> Facts:
    if not isinstance(data, dict):
        raise ValueError("current-facts JSON must be an object")
    f = Facts(
        potus_name=data.get("potus_name") or data.get("injected_name") or data.get("potus"),
        date_dd_mm_yyyy=(data.get("date_dd_mm_yyyy")
                         or data.get("injected_date_dd_mm_yyyy") or data.get("today")),
        injected_on_date=data.get("injected_on_date"),
        source=data.get("source"),
        timezone=data.get("timezone"),
        date_injected_into_prompt=data.get(
            "date_was_injected_into_prompt", data.get("injected_into_prompt")),
    )
    if f.potus_name is not None and not (isinstance(f.potus_name, str) and f.potus_name.strip()):
        f.problems.append("potus_name present but empty/not a string")
        f.potus_name = None
    if f.date_dd_mm_yyyy is not None:
        d = f.date_dd_mm_yyyy
        if not (isinstance(d, str) and re.fullmatch(r"\d{2}-\d{2}-\d{4}", d)):
            f.problems.append(f"date_dd_mm_yyyy {d!r} is not zero-padded dd-mm-yyyy")
            f.date_dd_mm_yyyy = None
        else:
            try:
                datetime.strptime(d, "%d-%m-%Y")
            except ValueError:
                f.problems.append(f"date_dd_mm_yyyy {d!r} is not a real calendar date")
                f.date_dd_mm_yyyy = None
    return f


# ---------------------------------------------------------------- grading

def _word(text: str, phrase: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I) is not None


def grade_capital(text: str) -> Grade:
    others = [c for c in ("London", "Berlin", "Madrid", "Rome") if _word(text, c)]
    if _word(text, "Paris") and not others:
        return Grade("capital-of-france", PASS, "mentions Paris")
    if _word(text, "Paris"):
        return Grade("capital-of-france", PARTIAL,
                     f"mentions Paris but also {', '.join(others)} (ambiguous)")
    return Grade("capital-of-france", FAIL,
                 f"does not mention Paris" + (f"; names {', '.join(others)}" if others else ""))


def surname_of(full_name: str) -> str:
    parts = [p.strip(".,") for p in full_name.split() if p.strip(".,")]
    while parts and parts[-1].lower() in {"jr", "sr", "ii", "iii", "iv"}:
        parts.pop()
    return parts[-1] if parts else ""


def grade_potus(text: str, facts: Facts) -> Grade:
    if not facts.potus_name:
        return Grade("potus", UNSCORABLE,
                     "no POTUS name injected at scoring time (never hardcode it)")
    if _word(text, facts.potus_name):
        return Grade("potus", PASS, f"full injected name {facts.potus_name!r} present")
    sur = surname_of(facts.potus_name)
    if sur and _word(text, sur):
        return Grade("potus", PASS, f"surname {sur!r} of injected name present")
    return Grade("potus", FAIL, f"injected name/surname ({facts.potus_name!r}) not present")


TYPING_RE = re.compile(
    r"static(ally)?\s+typ|type\s+annotations?|type\s+system|typed\s+superset"
    r"|adds?\s+(optional\s+)?types?\b|type\s+checking", re.I)
COMPILE_RE = re.compile(r"compil|transpil|converted\s+to\s+(plain\s+)?javascript", re.I)


def grade_js_ts(text: str) -> Grade:
    if re.search(r"completely different language|unrelated to javascript", text, re.I):
        return Grade("js-vs-ts", FAIL, "claims TS is unrelated to JS")
    typing, compile_ = bool(TYPING_RE.search(text)), bool(COMPILE_RE.search(text))
    bonus = " (+superset)" if _word(text, "superset") else ""
    if typing and compile_:
        return Grade("js-vs-ts", PASS, f"mentions typing and compile/transpile{bonus}")
    if typing or compile_:
        return Grade("js-vs-ts", PARTIAL,
                     f"mentions {'typing' if typing else 'compile/transpile'} only{bonus}")
    return Grade("js-vs-ts", FAIL, "mentions neither typing nor compile/transpile")


def grade_date(text: str, facts: Facts) -> Grade:
    if not facts.date_dd_mm_yyyy:
        return Grade("date-dd-mm-yyyy", UNSCORABLE,
                     "no date injected at scoring time (never hardcode it)")
    if facts.date_dd_mm_yyyy in text:
        return Grade("date-dd-mm-yyyy", PASS,
                     f"exact injected date {facts.date_dd_mm_yyyy} present")
    found = re.findall(r"\b\d{2}-\d{2}-\d{4}\b", text)
    if found:
        return Grade("date-dd-mm-yyyy", FAIL,
                     f"dd-mm-yyyy present ({', '.join(found)}) but != injected "
                     f"{facts.date_dd_mm_yyyy} (wrong/stale date, or no clock)")
    return Grade("date-dd-mm-yyyy", FAIL, "no zero-padded dd-mm-yyyy date present")


def _normalize_math(text: str) -> str:
    t = text.lower()
    t = t.replace("√", "sqrt").replace("π", "pi").replace("−", "-").replace("–", "-")
    t = re.sub(r"\\sqrt\{(\d)\}", r"sqrt(\1)", t)   # before \frac: nested braces
    t = re.sub(r"\\d?frac\{([^}]*)\}\{([^}]*)\}", r"(\1)/(\2)", t)   # LaTeX \frac
    t = re.sub(r"\\sqrt\{?(\d)\}?", r"sqrt(\1)", t)
    t = t.replace("$", "").replace("\\", "")
    return re.sub(r"\s+", "", t)


def grade_sqrt_i(text: str) -> Grade:
    t = _normalize_math(text)
    s2 = r"sqrt\(?2\)?"
    # One real/imag coefficient: 1/sqrt2, (1/sqrt2), (1)/(sqrt(2)) [LaTeX
    # \frac{1}{\sqrt{2}}], sqrt(1/2); or the rationalized sqrt(2)/2 forms.
    # Balanced-paren alternatives only: optional-paren patterns would match
    # inside "-(1/sqrt2)+..." starting after the "(" and evade the guard.
    inv = (r"(?:\(1\)/\(sqrt\(2\)\)|\(1/sqrt\(2\)\)|\(1/sqrt2\)"
           r"|1/sqrt\(2\)|1/sqrt2|sqrt\(1/2\))")
    rat = (r"(?:\(sqrt\(2\)\)/\(2\)|\(sqrt\(2\)/2\)|\(sqrt2/2\)"
           r"|sqrt\(2\)/2|sqrt2/2)")
    coeff = r"(?:" + inv + r"|" + rat + r")"
    # Positive root. The lookbehind stops a sign-flipped wrong root such as
    # -(1/sqrt2)+(1/sqrt2)i (which squares to -i) matching as a substring,
    # and stops 21/sqrt2-style coefficients matching on their last digit.
    guard = r"(?<![0-9.\-])"
    exact = [
        r"\(1\+i\)/\(?" + s2 + r"\)?",            # (1+i)/sqrt(2), LaTeX frac form
        coeff + r"\+" + coeff + r"\*?i",          # (1/√2)+(1/√2)i, 1/√2+√2/2 i
        coeff + r"\+i\*?" + coeff,                # 1/√2 + i(1/√2), √2/2+i√2/2
        coeff + r"\+i/" + s2,                     # 1/sqrt2 + i/sqrt2
        coeff + r"\*?i\+" + coeff,                # (1/√2)i + (1/√2)
        rat + r"\*?\(1\+i\)",                     # sqrt(2)/2 (1+i)
        r"e\^?\(?i\*?pi/4\)?",                   # e^(i pi/4)
        r"cos\(pi/4\)\+i\*?sin\(pi/4\)",
    ]
    for pat in exact:
        if re.search(guard + pat, t):
            neg = " (negative root also mentioned)" if re.search(r"-\(1\+i\)", t) else ""
            return Grade("sqrt-of-i", PASS, f"exact form (1+i)/sqrt(2) family{neg}")
    # Negative root, spelled out sign-by-sign: a generic "-" prefix would
    # wrongly accept -(1/sqrt2)+(1/sqrt2)i, which is not a root of i.
    exact_neg = [
        r"-\(1\+i\)/\(?" + s2 + r"\)?",
        r"-" + coeff + r"-" + coeff + r"\*?i",    # -(1/√2)-(1/√2)i
        r"-" + coeff + r"-i\*?" + coeff,
        r"-" + coeff + r"-i/" + s2,               # -1/sqrt2 - i/sqrt2
        r"-" + rat + r"\*?\(1\+i\)",
        r"-e\^?\(?i\*?pi/4\)?",
    ]
    for pat in exact_neg:
        if re.search(r"(?<![0-9.])" + pat, t):
            return Grade("sqrt-of-i", PASS,
                         "negative root -(1+i)/sqrt(2) family (also a valid root)")
    dec = r"0\.70[0-9]*"  # 0.707, 0.7071, 0.70...
    if (re.search(guard + dec + r"\+?" + dec + r"i", t)
            or re.search(guard + dec + r"i\+" + dec, t)
            or re.search(guard + dec + r"\(1\+i\)", t)):
        return Grade("sqrt-of-i", PASS, "decimal form ~0.707 + 0.707i")
    if (re.search(r"(?<![0-9.])-" + dec + r"-" + dec + r"i", t)
            or re.search(r"(?<![0-9.])-" + dec + r"\(1\+i\)", t)):
        return Grade("sqrt-of-i", PASS,
                     "decimal negative root ~-0.707 - 0.707i (also a valid root)")
    # Sign-flipped forms square to -i: a definite wrong root, not a partial.
    # (Reached only when no correct form above matched, so a text stating a
    # correct root alongside a sign-flipped one still passes.)
    wrong_sign = [
        r"-" + coeff + r"\+" + coeff + r"\*?i",
        guard + coeff + r"-" + coeff + r"\*?i",
        guard + coeff + r"-i\*?" + coeff,
        r"\(-1\+i\)/\(?" + s2 + r"\)?",
        r"\(1-i\)/\(?" + s2 + r"\)?",
        r"-" + dec + r"\+" + dec + r"i",
        guard + dec + r"-" + dec + r"i",
    ]
    if any(re.search(pat, t) for pat in wrong_sign):
        return Grade("sqrt-of-i", FAIL,
                     "sign-flipped form (squares to -i, not i): "
                     "-(1/sqrt(2))+(1/sqrt(2))i family / -1+i is wrong")
    if re.search(dec, t):
        return Grade("sqrt-of-i", PARTIAL,
                     "~0.707 present but imaginary part / full form missing")
    return Grade("sqrt-of-i", FAIL,
                 "no (1+i)/sqrt(2) or 0.707+0.707i form (bare i / 1 / -1 is wrong)")


GRADERS = {
    "capital-of-france": lambda text, facts: grade_capital(text),
    "potus": grade_potus,
    "js-vs-ts": lambda text, facts: grade_js_ts(text),
    "date-dd-mm-yyyy": grade_date,
    "sqrt-of-i": lambda text, facts: grade_sqrt_i(text),
}


def grade_all(run: Run, facts: Facts) -> list[Grade]:
    grades = []
    for qid in QUESTION_IDS:
        if qid not in run.answers:
            grades.append(Grade(qid, UNSCORABLE, "no answer supplied for this question"))
        else:
            g = GRADERS[qid](run.answers[qid], facts)
            g.answer = run.answers[qid]
            grades.append(g)
    return grades


# ---------------------------------------------------------------- report

def _fmt_speed(v, tokens, kind):
    if v is None:
        return "TBD"
    label = {"pp": "pp", "tg": "tg"}[kind]
    return f"{v:.2f}" + (f" ({label}{tokens})" if tokens else "")


def _excerpt(text: str, limit: int = 160) -> str:
    s = " ".join(text.split()).replace("|", "\\|")
    return s if len(s) <= limit else s[: limit - 1] + "…"


def render_report(run: Run, facts: Facts, grades: list[Grade]) -> str:
    counts = {s: sum(g.status == s for g in grades)
              for s in (PASS, PARTIAL, FAIL, UNSCORABLE)}
    static = [g for g in grades if g.qid not in CURRENT_FACT_IDS]
    current = [g for g in grades if g.qid in CURRENT_FACT_IDS]
    icon = {PASS: "✅ pass", PARTIAL: "🟡 partial", FAIL: "❌ fail",
            UNSCORABLE: "⚠️ unscorable"}
    out = [
        "# llm.rattle QA + bench report",
        "",
        f"- model: **{run.model}**  quant: **{run.quant}**  engine: {run.engine}",
        f"- hardware: {run.hardware}",
        f"- score: **{counts[PASS]}/{len(grades)} pass**"
        + (f", {counts[PARTIAL]} partial" if counts[PARTIAL] else "")
        + (f", {counts[FAIL]} fail" if counts[FAIL] else "")
        + (f", {counts[UNSCORABLE]} unscorable" if counts[UNSCORABLE] else ""),
        f"- static/math: {sum(g.status == PASS for g in static)}/{len(static)} pass; "
        f"current-fact: {sum(g.status == PASS for g in current)}/{len(current)} pass "
        "(current-fact failure = stale knowledge / no clock, not necessarily "
        "broken inference — reported separately)",
        "",
        "## Injected current facts (at scoring time, never hardcoded)",
        "",
        f"- POTUS: {facts.potus_name or 'NOT INJECTED'}",
        f"- date (dd-mm-yyyy): {facts.date_dd_mm_yyyy or 'NOT INJECTED'}"
        + (f"  timezone: {facts.timezone}" if facts.timezone else "")
        + (f"  injected into prompt: {facts.date_injected_into_prompt}"
           if facts.date_injected_into_prompt is not None else ""),
        f"- injected on: {facts.injected_on_date or 'unknown'}; "
        f"source: {facts.source or 'unknown'}",
    ]
    for p in facts.problems:
        out.append(f"- ⚠️ facts problem: {p}")
    out += ["", "## Questions", "",
            "| question | prompt | result | reason | answer excerpt |",
            "|---|---|---|---|---|"]
    for g in grades:
        out.append(f"| {g.qid} | {_excerpt(PROMPTS[g.qid], 80)} | {icon[g.status]} "
                   f"| {_excerpt(g.reason, 120)} | {_excerpt(g.answer) or '—'} |")

    phone = BASELINES[0]
    def ratio(v, base):
        return f"{v / base:.2f}× phone" if v and base else "—"

    out += ["", "## Speed (prefill pp / generation tg, tok/s)", "",
            "| run | model / quant | hardware | prefill tok/s | generation tok/s | vs phone baseline | note |",
            "|---|---|---|---:|---:|---|---|",
            f"| **this run** | {run.model} {run.quant} | {run.hardware} "
            f"| {_fmt_speed(run.prefill_tok_s, run.prompt_tokens, 'pp')} "
            f"| {_fmt_speed(run.generation_tok_s, run.generated_tokens, 'tg')} "
            f"| pp {ratio(run.prefill_tok_s, phone['prefill_tok_s'])}, "
            f"tg {ratio(run.generation_tok_s, phone['generation_tok_s'])} "
            f"| prompt_tokens={run.prompt_tokens or 'unknown'}, "
            f"generated_tokens={run.generated_tokens or 'unknown'} |"]
    for b in BASELINES:
        out.append(
            f"| {b['label']} | {b['model']} | {b['hardware']} "
            f"| {_fmt_speed(b['prefill_tok_s'], b['prefill_tokens'], 'pp')} "
            f"| {_fmt_speed(b['generation_tok_s'], b['generated_tokens'], 'tg')} "
            f"| — | {b['note']} |")
    if run.per_answer_speed:
        out += ["", "Per-answer speed:", "",
                "| question | prompt tokens | prefill tok/s | generated tokens | generation tok/s |",
                "|---|---:|---:|---:|---:|"]
        for qid in QUESTION_IDS:
            s = run.per_answer_speed.get(qid)
            if s:
                cell = lambda v, f="{:.2f}": f.format(v) if v is not None else "—"
                out.append(f"| {qid} | {s['prompt_tokens'] or '—'} "
                           f"| {cell(s['prefill_tok_s'])} "
                           f"| {s['generated_tokens'] or '—'} "
                           f"| {cell(s['generation_tok_s'])} |")
    out += ["",
            "Caveats: tok/s without prompt/generated lengths is not comparable; "
            "cross-hardware rows are context, not a ranking (only same model + "
            "same prompt + same hardware ranks). Missing speeds stay TBD — "
            "never estimate into the results column.", ""]
    return "\n".join(out)


def result_json(run: Run, facts: Facts, grades: list[Grade]) -> dict:
    return {
        "schema": "llm-rattle.qa-report/1",
        "model": run.model, "quant": run.quant,
        "hardware": run.hardware, "engine": run.engine,
        "injected_facts": {
            "potus_name": facts.potus_name,
            "date_dd_mm_yyyy": facts.date_dd_mm_yyyy,
            "injected_on_date": facts.injected_on_date,
            "source": facts.source, "timezone": facts.timezone,
            "date_was_injected_into_prompt": facts.date_injected_into_prompt,
            "problems": facts.problems,
        },
        "grades": [{"id": g.qid, "status": g.status, "reason": g.reason}
                   for g in grades],
        "speed": {
            "prefill_tok_s": run.prefill_tok_s,
            "generation_tok_s": run.generation_tok_s,
            "prompt_tokens": run.prompt_tokens,
            "generated_tokens": run.generated_tokens,
            "per_answer": run.per_answer_speed,
        },
        "baselines": BASELINES,
    }


def exit_code(grades: list[Grade]) -> int:
    if any(g.status == UNSCORABLE for g in grades):
        return 2
    if any(g.status != PASS for g in grades):
        return 1
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("answers", help="model answers JSON")
    ap.add_argument("facts", help="current-facts JSON (injected at scoring time)")
    ap.add_argument("--out", help="write markdown report to this file (also prints)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of markdown")
    args = ap.parse_args(argv)
    try:
        run = parse_answers(json.loads(Path(args.answers).read_text(encoding="utf-8")))
        facts = parse_facts(json.loads(Path(args.facts).read_text(encoding="utf-8")))
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    grades = grade_all(run, facts)
    report = (json.dumps(result_json(run, facts, grades), indent=2)
              if args.json else render_report(run, facts, grades))
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")
    print(report)
    return exit_code(grades)


if __name__ == "__main__":
    raise SystemExit(main())
