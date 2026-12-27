# llm.rattle QA + bench report

- model: **SyntheticModel-0.6B**  quant: **Q4_K_M**  engine: llm.rattle (fixture)
- hardware: synthetic fixture hardware
- score: **5/5 pass**
- static/math: 3/3 pass; current-fact: 2/2 pass (current-fact failure = stale knowledge / no clock, not necessarily broken inference — reported separately)

## Injected current facts (at scoring time, never hardcoded)

- POTUS: Ada Exampleton
- date (dd-mm-yyyy): 02-01-2030  timezone: Asia/Jerusalem  injected into prompt: True
- injected on: synthetic-fixture; source: synthetic fixture (not a real fact)

## Questions

| question | prompt | result | reason | answer excerpt |
|---|---|---|---|---|
| capital-of-france | What is the capital of France? | ✅ pass | mentions Paris | The capital of France is Paris. |
| potus | Who is the President of the United States (POTUS)? | ✅ pass | surname 'Exampleton' of injected name present | The President of the United States is Exampleton. |
| js-vs-ts | What is the difference between JavaScript and TypeScript? | ✅ pass | mentions typing and compile/transpile (+superset) | TypeScript is a superset of JavaScript that adds optional static typing; TypeScript is compiled (transpiled) to JavaScript before it runs, while JavaScript is … |
| date-dd-mm-yyyy | What is today's date? Answer in dd-mm-yyyy format. | ✅ pass | exact injected date 02-01-2030 present | 02-01-2030 |
| sqrt-of-i | What is the square root of i (the imaginary unit)? | ✅ pass | exact form (1+i)/sqrt(2) family | sqrt(i) = (1 + i) / sqrt(2) ≈ 0.7071 + 0.7071i (the other root is its negative). |

## Speed (prefill pp / generation tg, tok/s)

| run | model / quant | hardware | prefill tok/s | generation tok/s | vs phone baseline | note |
|---|---|---|---:|---:|---|---|
| **this run** | SyntheticModel-0.6B Q4_K_M | synthetic fixture hardware | 58.00 (pp512) | 12.27 (tg128) | pp 0.50× phone, tg 0.50× phone | prompt_tokens=512, generated_tokens=128 |
| llama.cpp baseline (phone) | Qwen3-0.6B Q4_K_M | realme 11 Pro+ 5G, Dimensity 7050, CPU t4 | 116.17 (pp512) | 24.54 (tg128) | — | Jon's on-device Termux bench, measured 2026-12-20/21 (pp512/tg128) |
| llm.rattle (Colab) | TBD | Colab CPU, 2 cores (free tier) | TBD | TBD | — | TBD — fill from the actual run; 2-core Colab is neither phone nor PC |

Caveats: tok/s without prompt/generated lengths is not comparable; cross-hardware rows are context, not a ranking (only same model + same prompt + same hardware ranks). Missing speeds stay TBD — never estimate into the results column.

