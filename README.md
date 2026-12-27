# llm.rattle

Verified Rattle LLM engine: Qwen-class inference with proved AVX2
quantized kernels (`asm fn`), built overnight 2026-12-26/27.

**The model works.** `engine-v17` (v15 + GQA pair_fused decode attention +
think-token mask fix; `engine-v16` decode-meta16 is HOLD) runs Qwen3-0.6B Q4_K_M end to end
in Rattle — GGUF loader, byte-BPE tokenizer (encode + decode),
28-layer transformer (QK-norm, RoPE, GQA, SwiGLU, tied embeddings),
KV cache, sampler — and answers basic questions, e.g. greedy
ChatML empty-think: "The capital of France is **Paris**."

North star: run Qwen models faster than ggml on comparable
hardware. Not there yet — see Speed. Later Qwen versions
(3.5/3.8/4) are planned after Qwen3, with metadata-driven arch
params rather than hard-coded 0.6B shapes.

## Speed [VM t1] / [VM t2]

Qwen3-0.6B-Q4_K_M, pp128 / decode, medians of 5 interleaved
rounds, same window (`bench-fair4/`, attempt 2; two contended
attempts archived in tier0, not quoted):

| [VM t1] | prefill tok/s | decode tok/s |
|---|---:|---:|
| llm.rattle engine-v12 orig-drop | 57.18 | 28.30 |
| llm.rattle engine-v12 repack | 49.56 | 27.61 |
| ggml (llama.cpp b13368) | 122.74 | 38.95 |

So engine-v12 is **46.6% of ggml prefill, 72.7% of ggml
decode** [VM t1] (paired medians 47.1% / 75.9%).
`engine-v13` (Q6 prefill n8 tile, bit-identical) adds
**+7.3% orig-drop prefill paired** (probe median 61.43 vs
58.72 [VM t1]); `engine-v14` (Q4 vector epilogue) adds a
further **+4.3% paired** (probes pooled n=12, repack control
0.999), i.e. orig-drop prefill roughly 64-66 tok/s in probe
windows, about 52-54% of ggml [VM t1] (not same-window).
`engine-v15` integrates repack Q6 n8 + repack Q4 vector
epilogue: **repack pp128 paired +14.4%** vs v14 (probe
medians ~60.0 tok/s [VM t1]), bit-identical. Decode slice
`perf-decode-next/` (Q4 slice-meta16-u8, stream paired
1.026 [VM t1]) integrated as `engine-v16` is **HOLD**:
bit-identical but paired decode pooled 0.996 [VM t1] for
+45.5 MiB RSS. `perf-attention-next/` pair_fused decode
attention (GQA pair-share, bit-identical, paired 1.193
ctx128 [VM t1], projected decode +1.7%) is the next
integration candidate. `engine-v17` ships it plus the
think-mask fix: bit-identical, paired decode pooled
**+1.3%** repack pp128 gen128 (n=14) [VM t1], RSS flat;
final same-window v17-vs-ggml fair bench pending.

Threaded [VM t2] (never compare to [VM t1] ggml):
engine-threaded2 orig-drop pp128 79.08 / decode 37.14 vs
ggml [VM t2] 168.96 / 42.84 — **46.8% prefill, 86.7%
decode** [VM t2]. VM quota (~1.5 shared CPUs) caps t2
scaling; do not extrapolate to unquota'd hardware.

Caveats: llama-bench tg128 is depth-0 while engine decode is
ctx 128-254 (engine handicapped); ggml loads its zen4
AVX-512/VNNI backend, engine is portable SIMD only; VM
numbers swing with steal/contention, so only same-window
interleaved ratios are quoted and numbers are never compared
across machines ([VM] vs [Colab 2-core] vs [GH Actions]).
Remaining gap: prefill matmat first, decode kernel second.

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
- With the mask fix (now integrated in `engine-v17/`;
  originally `qa-thinkfix/`, unmask think pair only,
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
- `crates/matvec-q6-proved/` — Q6_K row T_b exact, tight
  bound |T_b| <= 133169152. PROVED [GH Actions] dispatch
  52046339271 (all 5 crates, binaries + oracle checks run).

Honesty note: the **engine itself is an unproved build**
(`--unproved -O3`). The proved artifacts are the kernel crates
above; wiring them into the engine's hot path, and proving the
transformer/loader/tokenizer, is future work. Engine correctness
is currently checked by bit-identical ids/checksums against the
previous engine version and Python oracles (`check.py` per
engine dir).

## Run engine-v17

Needs: Open Rattle compiler checkout and the model file
`Qwen3-0.6B-Q4_K_M.gguf` (unsloth/Qwen3-0.6B-GGUF,
396,705,472 B, sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`).
`build.sh` currently hardcodes the VM layout
(`~/workspace/openrattle-01736db1`, `~/workspace/llm-rattle-tier0/`);
adjust `ROOT`/`HERE` for other machines.

```bash
cd engine-v17
bash build.sh
taskset -c 1 ./engine_v17 ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "What is the capital of France?" --gen 32 \
  --prefill orig-drop
python3 bench.py   # pp128 gen128, orig/repack
bash run_checks.sh   # bit-identical vs v15 + think regression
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

Dispatch 52046339271 [GH Actions] went **all green (python +
unproved + proved, all 5 proved crates built, binaries run,
oracle checks pass)**; proved cold run measured 11m41s
earlier, warm ~1-4 min. `unproved` is a required gate;
`proved` is a gate since warm repeat 52047270350 green.
CI is a correctness/proof gate, never a perf source — runner
numbers are labelled [GH Actions] and not compared to [VM].

## Layout

- `crates/` — proved kernel crates (above)
- `engine-v17/` — current shipped engine (`engine-v16/` is a
  HOLD record; earlier `engine-*` dirs are the overnight
  iteration history: scalar → intdot → repack → prefill →
  v2…v17, each with bench/check logs)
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
