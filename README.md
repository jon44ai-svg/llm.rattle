# llm.rattle

Verified Rattle LLM engine: Qwen-class inference with proved AVX2
quantized kernels (`asm fn`), built overnight 2026-12-26/27.

**The model works.** `engine-v12` runs Qwen3-0.6B Q4_K_M end to end
in Rattle — GGUF loader, byte-BPE tokenizer (encode + decode),
28-layer transformer (QK-norm, RoPE, GQA, SwiGLU, tied embeddings),
KV cache, sampler — and answers basic questions, e.g. greedy
ChatML empty-think: "The capital of France is **Paris**."

North star: run Qwen models faster than ggml on comparable
hardware. Not there yet — see Speed. Later Qwen versions
(3.5/3.8/4) are planned after Qwen3, with metadata-driven arch
params rather than hard-coded 0.6B shapes.

## Speed [VM t1]

Single thread on the VM, Qwen3-0.6B-Q4_K_M, pp128 / decode:

| | prefill tok/s | decode tok/s |
|---|---:|---:|
| llm.rattle engine-v12 (probe/paired windows) | ~58 | ~30 |
| ggml (llama.cpp, fair v11 window) | ~117 | ~38 |

That is roughly **50% of ggml prefill, ~79% of ggml decode**
[VM t1], but v12 has not yet had its own same-window fair
bench against ggml: the v12 figures are probe/paired-window
numbers and the ggml figures are from the fair engine-v11
window, so treat the ratio as an estimate until bench-fair
for v12 lands. VM numbers swing with steal/contention;
numbers are never compared across machines ([VM] vs
[Colab 2-core] vs [GH Actions] vs phone). The remaining gap
is prefill matmat first, decode kernel second. Threading:
`engine-threaded2` [VM] t2 is the sweet spot under the VM
CPU quota (prefill paired ~1.23-1.25x, decode ~1.04-1.15x,
bit-identical); t4 prefill scales but decode regresses under
quota — do not extrapolate t4 to unquota’d hardware.

## QA

Five basic questions (capital of France, current US president,
JS vs TS, today's date dd-mm-yyyy, sqrt(i)):

- Empty-think greedy alone: **1/5** — the other failures are
  0.6B knowledge limits (stale president, wrong date with no
  clock, reversed JS/TS), not wiring errors; output is coherent.
- With fit prompting (date in system prompt for president/date,
  thinking mode gen512 for JS-vs-TS and sqrt(i)): **5/5** on the
  intdot-era engine.
- engine-v12 as shipped: **strict 3/5, scorer 4/5 (simd)** —
  root cause found 2026-12-27: `generatable()` masked the
  `<think>`/`</think>` special tokens (kind=4), so thinking
  mode could never start. Prompt ids were correct.
- With the mask fix (`qa-thinkfix/`, unmask think pair only,
  empty-think + pp128 gen_sha unchanged): **scorer 5/5 and
  fit/human 5/5 at gen512; strict complete finals 5/5 at
  gen1024** (Q5 think alone is 828 tokens) [VM t1]. Answers:
  Paris; Donald Trump (with a wrong "since 2017" gloss);
  TypeScript is a superset of JavaScript adding type checking,
  compiled to JavaScript; 26-12-2026; sqrt(i) = √2/2 + i√2/2.

## Proved crates

Proved builds (Bazel, no weakened contracts, axioms, or holes)
pass for:

- `crates/q4k-asm/` — Stage A `vpmaddubsw` maddubs dot kernel
  (`asm fn`), exact integer dot. [Colab 2-core] asm 5.529
  Gelem/s vs scalar 4.932 (1.12x; ~27% of ggml-equivalent
  Gelem/s — GB/s is not comparable, unpacked 2 B/elem vs
  Q4_K packed 0.5625 B/elem).
- `crates/q4k-block/` — exact Q4_K block S/M (8x proved
  maddubs_dot, bsums proved, not trusted), checksum -5480483.
- `crates/q6k-block/` — exact Q6_K block dot, checksum -13529861.
- `crates/matvec-proved/` — Q4_K row S/M exact,
  row_checksum -2168985.
- `crates/matvec-q6-proved/` — in progress; last proved-CI
  failure was one `t-sum-bound` grind step limit, fixed
  locally with an abstract `t-sum-step` lemma; awaiting the
  next proved CI dispatch verdict. Not proved yet.

Honesty note: the **engine itself is an unproved build**
(`--unproved -O3`). The proved artifacts are the kernel crates
above; wiring them into the engine's hot path, and proving the
transformer/loader/tokenizer, is future work. Engine correctness
is currently checked by bit-identical ids/checksums against the
previous engine version and Python oracles (`check.py` per
engine dir).

## Run engine-v12

Needs: Open Rattle compiler checkout and the model file
`Qwen3-0.6B-Q4_K_M.gguf` (unsloth/Qwen3-0.6B-GGUF,
396,705,472 B, sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`).
`build.sh` currently hardcodes the VM layout
(`~/workspace/openrattle-01736db1`, `~/workspace/llm-rattle-tier0/`);
adjust `ROOT`/`HERE` for other machines.

```bash
cd engine-v12
bash build.sh
taskset -c 1 ./engine_v12 ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "What is the capital of France?" --gen 32 \
  --prefill orig-drop
python3 bench.py   # pp128 gen128, orig/repack
python3 check.py   # bit-identical ids/checksums vs v11
```

`--prefill orig-drop` is fastest prefill (~873 MiB peak RSS);
default repack chunk128 uses ~514 MiB at somewhat lower prefill
and the same decode.

## CI (GitHub Actions)

`.github/workflows/ci.yml`, notes in `docs/GITHUB-ACTIONS.md`.
No secrets; only the workflow's own `GITHUB_TOKEN`. The Open
Rattle compiler is pinned by commit + sha256 and verified before
use.

- `python` — required gate on push/PR: QA scorer, GGUF reference
  parser, tokenizer toy-BPE, kernel oracle self-tests.
- `unproved` — unproved Rattle builds + model-free diffs
  (crates, engine-synth, tokenizer, GGUF parser).
- `proved` — proved Bazel builds, `workflow_dispatch`/schedule
  only (weekly schedule keeps caches alive).

A full dispatch run has gone **all green (python + unproved +
proved)**; proved cold run measured 11m41s. The proved job
last failed only on the `matvec-q6-proved` grind limit
above; the fix is in this tree, verdict pending redispatch.
CI is a correctness/proof gate, never a perf source — runner
numbers are labelled [GH Actions] and not compared to [VM].

## Layout

- `crates/` — proved kernel crates (above)
- `engine-v12/` — current engine (earlier `engine-*` dirs are the
  overnight iteration history: scalar → intdot → repack →
  prefill → v2…v12, each with bench/check logs)
- `loader/` — GGUF loader (Python reference + Rattle parser,
  typed getters, `validate_qwen3`; validated on the real file:
  H1024 L28 I3072 nq16 nkv8 D128, vocab 151936, tied, 310 tensors)
- `tokenizer/` — Qwen3 byte-BPE design, decode + encode slices,
  exact on the real 151936 vocab
- `transformer/`, `transformer-s0/`, `transformer-s1/` — wiring
  design + synthetic layer/multi-layer references vs f64 oracle
- `kernels/` — Q4_K/Q6_K kernel designs + exact integer references
- `qa-bench/`, `qa-final*/` — QA gate questions, scorer, bench harness
- `bench-fair*/`, `perf-*/`, `profile*/` — interleaved ggml
  comparisons and kernel perf probes
- `docs/OVERNIGHT-2026-12-26.md` — timestamped overnight log
- `docs/GITHUB-ACTIONS.md` — CI evaluation + operating notes
