# qa-bench — llm.rattle QA / bench harness (isolated, 2026-12-26 overnight)

No Colab, no q4k-asm crate edits. Three deliverables:

- `qa_questions.json` — Jon's basic questions (capital of France, POTUS,
  JS vs TS, date dd-mm-yyyy, sqrt of i) with expected-answer checks.
  **Date and POTUS are flagged `needs_current_fact`**: expected values are
  intentionally `null` and must be injected/verified at runtime, never
  hardcoded here.
- `bench.py` — parses `maddubs {variant} elements=N best_ns=N checksum=N`
  lines (new integer format) into Gelem/s and GB/s at 2 bytes/elem,
  asm-vs-scalar table with speedup + checksum-match verdict.
  `python3 bench.py <log>`, stdin, `--json`, `--self-test`.
  Compare Gelem/s (not GB/s) against ggml Q4_K; see caveats in output.
- `model_bench_template.md` — per-run prefill/decode tok/s record
  (prompt, hardware, model/quant) + llama.cpp baselines from Jon's
  memory (phone Qwen3-0.6B Q4_K_M pp512 116.17 / tg128 24.54; PC
  Ryzen 5 3450U Q4 decode ~44.79, model unspecified — flagged; Colab
  CPU 2 cores = tonight's TBD row).

`synthetic_bench_output.log` is a test fixture only, not a real result.

## scorer.py — QA grading + speed report

Grades raw model answers against the 5 questions and renders a markdown
report (pass/partial/fail/unscorable per question, static vs current-fact
split, speed table vs phone baseline pp512 116.17 / tg128 24.54 tok/s and
the Colab-CPU-2-core TBD row; missing speeds stay TBD).

```sh
python3 scorer.py answers.json current-facts.json [--out report.md] [--json]
python3 -m unittest test_scorer -v
```

- answers JSON: `model`, `quant`, `hardware`, `generation_tok_s`,
  `prefill_tok_s`, `prompt_tokens`, `generated_tokens`, and `answers`
  mapping question id -> text (or `{text, generation_tok_s, ...}` per
  answer; run speed then defaults to the per-answer median).
- current-facts JSON: `potus_name` + `date_dd_mm_yyyy` **injected at
  scoring time** (verified that day, with `source`/`injected_on_date`/
  `timezone`/`date_was_injected_into_prompt` recorded in the report).
  Nothing current is hardcoded in `scorer.py`; a missing/invalid fact
  makes that question **unscorable** (exit 2), not a model fail.
  Exit 0 = all pass, 1 = any fail/partial.
- Grading: Paris (other capital also named = partial); POTUS full name or
  surname; JS/TS needs typing **and** compile/transpile (one = partial,
  "superset" is bonus); exact injected dd-mm-yyyy string; sqrt(i) accepts
  (1+i)/sqrt(2) family incl. LaTeX/√ forms, negative root, and
  ~0.707+0.707i (lone 0.707 = partial).
- `fixtures/` are synthetic only (fake POTUS "Ada Exampleton", date
  02-01-2030): pass / fail / partial answer sets, synthetic current
  facts, and the generated pass report. Not measurements.
