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
