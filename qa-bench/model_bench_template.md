# Model bench template — llm.rattle (fill one copy per run)

Use when/if model inference runs. Kernel-only numbers go through
`bench.py` (maddubs Gelem/s + GB/s); this template is for end-to-end
prefill/decode tok/s. Never quote a tok/s number without prompt,
hardware, model, and quant filled in. Cross-hardware rows are context,
not a ranking: only same-model + same-prompt + same-hardware rows are
directly comparable.

## Run record (copy, fill every field; write `unknown`, never guess)

| field | value |
|---|---|
| date/time (IST) | |
| engine + version/commit | llm.rattle / llama.cpp / other: |
| model (exact name + size) | |
| quant (exact, e.g. Q4_K_M) | |
| hardware (CPU/GPU, cores/threads used) | |
| RAM / ctx length | |
| prompt (exact text, or file + sha) | |
| prompt tokens (prefill length) | |
| generated tokens (decode length) | |
| sampling (temp / top-p / seed) | |
| prefill tok/s (pp) | |
| decode tok/s (tg) | |
| time to first token (s) | |
| QA gate result (qa_questions.json: pass/partial/fail per question) | |
| runtime facts injected (date/POTUS: value + source + in-prompt?) | |
| notes (thermal, plugged in, background load, cache state) | |

JSON form (same fields, for scripts):

```json
{
  "schema": "llm-rattle.model-bench/1",
  "datetime_ist": null,
  "engine": null, "engine_version": null,
  "model": null, "quant": null,
  "hardware": null, "threads": null, "ram_gb": null, "ctx": null,
  "prompt": null, "prompt_tokens": null, "generated_tokens": null,
  "sampling": {"temperature": null, "top_p": null, "seed": null},
  "prefill_tok_s": null, "decode_tok_s": null, "ttft_s": null,
  "qa": {"capital-of-france": null, "potus": null, "js-vs-ts": null,
         "date-dd-mm-yyyy": null, "sqrt-of-i": null},
  "runtime_facts": {"date_dd_mm_yyyy": null, "potus": null, "source": null,
                    "injected_into_prompt": null},
  "notes": null
}
```

Definitions (llama.cpp convention): **prefill / pp** = prompt-processing
tok/s over the prompt length named (pp512 = 512 prompt tokens);
**decode / tg** = generation tok/s over the generated length named
(tg128 = 128 generated tokens). State the lengths — tok/s without them
is not comparable.

## llama.cpp baselines from Jon's memory (context rows, not targets)

| engine | model / quant | hardware | prefill tok/s | decode tok/s | source / caveat |
|---|---|---|---:|---:|---|
| llama.cpp | Qwen3-0.6B Q4_K_M | realme 11 Pro+ 5G, Dimensity 7050, CPU t4 | 116.17 (pp512) | 24.54 (tg128) | Jon's on-device Termux bench, measured baseline (memory, 2026-12-20/21). Pin `-ngl 0`; Mali-G68 Vulkan was slower. |
| llama.cpp | **model unspecified in memory extract — FLAG: do not assume** / Q4 (Q4_K_M decode context) | PC Ryzen 5 3450U (4C/8T, AVX2, 16 GB) | — | ~44.79 | Jon's wave3 CPU-inference research (memory, 2026-12-20). Model name not in the extract available tonight; fill from wave3 docs before using as a comparison target. Vega 8 won prefill (~133 vs 64 tok/s) but lost Q4_K_M decode (39.98 vs 44.79 CPU) in that research. |
| llm.rattle (tonight, TBD) | TBD | Colab CPU, 2 cores (free tier; AMD EPYC 7B12 per crate-design-bench.md) | TBD | TBD | Tonight's run slot. 2-core Colab is neither phone nor PC: report it as its own row, compare kernel Gelem/s same-machine (scalar/simd/ggml denominators), and do not rank tok/s against the phone/PC rows above. |

## Reporting rules

1. Prefill and decode separately, each with its token length (ppN/tgN).
2. Prompt text verbatim (QA prompts from `qa_questions.json` for the
   basic-questions gate; a fixed longer prompt for pp512-style runs).
3. Hardware + threads + plugged-in/thermal state; phone numbers after
   sustained benches can be thermally capped (seen 2026-12-21/22) —
   note cool-down and confirm the known baseline reproduces first.
4. Date/POTUS QA: record injected runtime values + source; classify
   stale-knowledge failures separately from inference failures.
5. No fake/estimated tok/s in the results column: estimates go in
   notes, labelled as estimates.
