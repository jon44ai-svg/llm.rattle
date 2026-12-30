# llm.rattle

Verified Rattle LLM engine: Qwen-class inference with proved AVX2
quantized kernels (`asm fn`), built overnight 2026-12-26/27.

New here? Read [STATUS-ELI15.md](STATUS-ELI15.md) for a plain-English status.

**The model works.** Shipped engine is `engine-v20-residue`
(promoted 2026-12-28 21:51 IST, s687, Jon's decision after
s648 speed PASS + s685 KL PASS): previous shipped
`engine-v20-vnni` (s416) + prefill data-movement diet +
decode glue (identity-exact, KL 0.0 vs v20), foreign-C VNNI
decode/prefill TUs (**UNPROVED foreign TU** — oracle/ASan-tested,
not machine-proved; Jo approved foreign-C 2026-12-28), default
`--vnni auto` (measured decode dispatch, per-tensor portable
fallback, `--vnni off` bit-identical, gen_sha identical).
Evidence: s648 [GH Actions t1] paired residue/v20 pp128 pp
**1.0446x** / decode **1.0182x**, residue/ggml 0.7130/1.0785;
s685 [VM t1] logits bitwise == v20, direct KL 0.0. Rollback
pointer: `engine-v20-vnni`. (v20 evidence [GH Actions t1]
runs 52243628725 + 52248069045: paired vs kvauto pp 2.2151x /
decode 0.9854x.) Base:
`engine-v19-kvauto` (promoted 2026-12-28,
s428, Jon's option B+) + Q4/Q6 slice-hoist kernels; the v19
stack on `engine-v17`
(top-k sampler, i16-wrap fix, guards, parallel load, strict GGUF,
optstrict/shapepolicy) with runtime `--kv f32|f16|auto` — default
`f32` bit-identical to v17, `--kv auto` opt-in resolves f16 at
cap>=4096 (T=4096). It runs Qwen3-0.6B Q4_K_M end to end
in Rattle — GGUF loader, byte-BPE tokenizer (encode + decode),
28-layer transformer (QK-norm, RoPE, GQA, SwiGLU, tied embeddings),
KV cache, sampler — and answers basic questions, e.g. greedy
ChatML empty-think: "The capital of France is **Paris**."

North star: run Qwen models faster than ggml on comparable
hardware. Not there yet — see Speed. Later Qwen versions
(3.5/3.8/4) are planned after Qwen3, with metadata-driven arch
params rather than hard-coded 0.6B shapes.

## Speed

Shipped `engine-v20-residue` vs ggml (llama.cpp b13368), same
machine/model/threads, interleaved rounds, paired medians —
Qwen3-0.6B Q4_K_M, [GH Actions t1] Xeon 6975P-C, 7 rounds
(`bench-s648/`, run 52355110766, 2026-12-28):

| shape | llm.rattle tok/s | ggml tok/s | paired residue/ggml |
|---|---:|---:|---:|
| prefill pp128 | 175.66 | 246.56 | **0.7130** |
| decode gen128 (pp128 shape) | 22.17 | 20.35 | **1.0785** |
| prefill pp256 | 166.66 | 246.64 | 0.6760 |
| prefill pp512 | 137.30 | 217.76 | 0.6275 |
| prefill pp1024 | 97.24 | 171.82 | 0.5651 |
| decode after pp512 | 20.64 | 20.64 | 0.9795 |
| decode after pp1024 | 16.59 | 19.15 | 0.8587 |
| decode at ctx512 | 19.45 | 14.29 | **1.3657** |
| decode gen512 (long answer) | 21.89 | 18.08 | **1.2138** |

So decode already leads ggml at short prompts (+7.9% pp128) and
pulls further ahead at deep context (1.37x) and on long
generations (1.21x); prefill is the gap (0.71 at pp128, falling
to 0.57 at pp1024), and decode slips behind by pp1024. North
star (>=1.05 both axes in a named stratum) is NOT met — prefill
first, decode kernel second. Identity exact in this suite
(`gen_sha 6f9867799d6f`); ablation A/A inside the 0.98-1.02 gate.
Qwen3-1.7B [VM t1] (`models-qwen3-1p7b/`): paired engine/ggml
0.8696 prefill / 0.7744 decode — behind on both.
Promotion candidate `engine-v20-stack` (residue + vendor-dispatched
B-tile cap + s709 diet2) is NOT shipped: its clean AMD speed gate
failed on 2026-12-30 (s720/s721). EPYC 9V45 (run 52730361234, 9
rounds) read prefill 1.1902 pp128 / 1.1472 pp512 but A/A IQR
0.0301/0.0348 > 0.03 (inconclusive) and decode tg128 0.9832 < 0.99
(FAIL); replication EPYC 7763 (run 52823347692, 15 rounds) gave
pp 1.0158/1.0194 (FAIL >=1.05, A/A clean) and tg 1.0027/1.0017
(pass). Combined pre-registered rule NOT PASS. Prior EPYC 9V74
pp128 was **1.2032**; the B-tile prefill gain is host-generation
dependent (9V45/9V74 yes, 7763 ~no). Identity exact, KL 0.0
throughout. Promotion call is back with Jon: park, or price
host-generation dispatch before any new case. Detail:
`bench-stack-amd/README.md`, addendum in
`docs/PROMOTION-STACK-S703-PACKET.md`.

History: the earlier [VM t1] table (`archive/bench-fair5/`,
engine-v17, 5 rounds) read 64.39 / 28.45 tok/s vs ggml 122.01 /
37.89 — 52.8% prefill, 75.1% decode. The VM host CPU changed under
the same `[VM t1]` label (EPYC 9D64 -> 7D13, s695: pp parity
1.0400 vs original 0.9952 bands FAILED), so old [VM] absolutes and
ratios are not comparable across sessions; since s717 labels carry
the host CPU and the harness refuses cross-host / unknown-host
comparisons. Quote same-run interleaved pairs only
(`bench/harness/`). Threaded [VM t2]
numbers (`engine-threaded2` 79.08 / 37.14 vs ggml 168.96 / 42.84,
46.8% / 86.7%) are from that same old generation under the same
caveat; the VM quota (~1.5 shared CPUs) caps t2 scaling.

Caveats: llama-bench tg128 is depth-0 while engine decode is
ctx 128-254; ggml loads its zen4 AVX-512/VNNI backend, engine
is portable SIMD only. Numbers are never compared across
machines ([VM] vs [Colab 2-core] vs [GH Actions]).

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
  originally `archive/qa-thinkfix/`, unmask think pair only,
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
archive/transformer/loader/tokenizer, is future work. Engine correctness
is currently checked by bit-identical ids/checksums against the
previous engine version and Python oracles (`check.py` per
engine dir).

## Run the shipped engine (engine-v20-residue)

Needs: Open Rattle compiler checkout and the model file
`Qwen3-0.6B-Q4_K_M.gguf` (unsloth/Qwen3-0.6B-GGUF,
396,705,472 B, sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`).
`build.sh` currently hardcodes the VM layout
(`~/workspace/openrattle-01736db1`, `~/workspace/llm-rattle-tier0/`);
adjust `ROOT`/`HERE` for other machines.

```bash
cd engine-v20-residue
bash build.sh   # binary to /tmp/residue-combined/engine_residue (OUT= to override)
taskset -c 1 /tmp/residue-combined/engine_residue ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "What is the capital of France?" --gen 32
python3 check.py   # gen_sha pins both --kv modes, probe flips
```

Flags: `--vnni auto|off|prefill|decode|all` (default auto;
foreign TU UNPROVED, off bit-identical), `--kv f32|f16|auto`
(default f32; auto = f16 iff prompt+gen cap>=4096),
`--load-threads N`, `--score`. Extreme
inputs fail loud (`error: guard:`); duplicate/overlap/wrong-typed
GGUF metadata clean-rejects. Previous shipped
`engine-v20-vnni/` (s416) is the rollback pointer;
`engine-v19-kvauto-decode2/` (s660) before it;
`engine-v19-kvauto/` (s428) before it; `engine-v17/` keeps
its own run section history (`bench.py`, `run_checks.sh`).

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
- `engine-v20-residue/` — current shipped engine
  (promoted 2026-12-28 s687; foreign-C VNNI TUs UNPROVED,
  `--vnni auto` default); `engine-v20-vnni/` — previous
  shipped engine (promoted 2026-12-28 s416), rollback
  pointer; `engine-v19-kvauto-decode2/` —
  previous shipped engine (promoted 2026-12-28 s660),
  rollback pointer; `engine-v19-kvauto/` — shipped before
  that (promoted 2026-12-28 s428);
  `engine-v17/` — earlier shipped engine,
  rollback pointer (`archive/engine-v16/` is a
  HOLD record; earlier `engine-*` dirs are the overnight
  iteration history: scalar → intdot → repack → prefill →
  v2…v17, each with bench/check logs)
- `loader/` — GGUF loader (Python reference + Rattle parser,
  typed getters, `validate_qwen3`; validated on the real file:
  H1024 L28 I3072 nq16 nkv8 D128, vocab 151936, tied, 310 tensors)
- `tokenizer/` — Qwen3 byte-BPE design, decode + encode slices,
  exact on the real 151936 vocab
- `archive/transformer/`, `archive/transformer-s0/`, `archive/transformer-s1/` — wiring
  design + synthetic layer/multi-layer references vs f64 oracle
- `kernels/` — Q4_K/Q6_K kernel designs + exact integer references
- `qa-bench/`, `qa-final*/` — QA gate questions, scorer, bench harness
- `archive/bench-fair*/`, `perf-*/`, `profile*/` — interleaved ggml
  comparisons and kernel perf probes
- `docs/archive/OVERNIGHT-2026-12-26.md` — timestamped overnight log
- `docs/GITHUB-ACTIONS.md` — CI evaluation + operating notes
