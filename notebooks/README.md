# notebooks — Colab benchmarking

## llm-rattle-bench-colab.ipynb

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jon44ai-svg/llm.rattle/blob/main/notebooks/llm-rattle-bench-colab.ipynb)

Open it in Colab (badge above, or File → Open notebook → GitHub →
`jon44ai-svg/llm.rattle` → `notebooks/llm-rattle-bench-colab.ipynb`),
then Runtime → Run all. Free-tier CPU runtime is enough (~2 cores);
no GPU, no secrets, no Drive needed.

What it does, in order:

1. **Parameters** — engine dir, release tag, pinned commits/hashes,
   expected `gen_sha`, threads, rounds. This cell is the update surface.
2. **Environment report** — CPU model, SIMD flags, RAM, loadavg.
   Record it with any numbers you quote.
3. **Download + verify** — compiler zip and Qwen3-0.6B Q4_K_M GGUF from
   the llm.rattle GitHub release; sha256 checked before anything runs.
   Idempotent: re-running skips assets whose hashes already match.
4. **Clone + install** — llm.rattle (`main`) and Open Rattle at the
   pinned commit; compiler placed at `rattle/build/rattle`, re-verified.
5. **Build engine (unproved)** — `--unproved -O3`; gate is zero
   `simplify` notes in the build log.
6. **QA gate** — "What is the capital of France?" must answer Paris.
7. **Bench pp128/gen128** — orig-drop vs repack, interleaved rounds
   (default 5, order rotated), `taskset`-pinned, median tok/s,
   `gen_sha` checked against the pinned expectation. If you set
   `LLAMA_BENCH` to a `llama-bench` binary built/downloaded **in the
   same session**, ggml runs interleaved in the same rounds and ratios
   are reported; otherwise the run is engine-only and no ggml ratio
   may be quoted.
8. **Micro-benches** — `perf-roofline/` (s118) and `perf-dispatch/`
   (s133) if present on the cloned ref; skipped cleanly if not.
9. **v18/v19 candidates (optional, off by default)** — set
   `CANDIDATE_DIRS` in the parameters cell (known dirs listed there
   with verdicts and per-dir gate specs: `engine-v19-topk` promotion
   candidate s189, `engine-v19` s184, `engine-v19-kvf16` s192,
   i16fix, fusedrope, argmax, simdquant, topk, kvf16, parload,
   fusedgateup, fusedswiglu do-not-ship, ppl tool). Each is built
   unproved (simplify-note count within its spec allowance — 0, or 1
   known note for kvf16 dirs) and benched paired/interleaved vs the
   v17 repack contender; paired median pp/decode/load ratios
   `[Colab tN]` are the claim (load ratio is the parload claim;
   greedy harness does not measure the top-k temp gain), `gen_sha`
   must match the spec pin (`6f9867799d6f` bit-identical,
   `4a9dee8c4031` kvf16 numerics). `engine-v17` remains the shipped
   default until a quiet paired bench + Jon's call promotes a
   candidate.
10. **Findings summary** — 2026-12-27 wave results (v19 stack
    s184/s189/s192, top-k s154/s182/s193, i16 s181, KV
    s149/s150/s163/s188/s203, parload s202, roofline/dispatch, asm
    blocker, speculative NO-GO, nulls, perplexity), all **[VM t1]**
    context, not Colab expectations.
11. **Proved crates (optional, off by default)** — pointer to the
    `proved` job in `.github/workflows/ci.yml`; `jobs=2` on free tier.
12. **Results summary** — a markdown table labelled `[Colab t1]` /
    `[Colab t2]` (plus candidate ratios when run), ready to paste
    into a kanban note or report.

## Labelling rules

Every number carries machine + threads: `[Colab t1]` here. **Never
compare Colab absolutes to [VM], [GH Actions], or phone numbers.**
Reference, different machine: engine-v17 orig pp128 64.39 / decode
28.45 tok/s vs ggml b13368 pp 122.01 / tg 37.89 (52.8% / 75.1%)
**[VM t1]** (`bench-fair5/`).

## Update checklist (CLAUDE.md rule 11)

Update the notebook **in the same PR** whenever any of these change:

- [ ] Engine version (`ENGINE_DIR`, `ENGINE_BIN`, expected `gen_sha`)
- [ ] Compiler pin (release tag, zip/binary sha256, Open Rattle commit)
- [ ] Model (file name, sha256, release asset)
- [ ] Bench method (ids file, chunk sizes, rounds, contender flags)
- [ ] Reference numbers quoted in the notebook intro and this README
- [ ] Candidate dirs / findings section still match `main`
      (`CANDIDATE_DIRS` comment list + verdicts, findings numbers)
- [ ] Outputs cleared before commit (no baked-in results, no secrets)

Last refresh: 2026-12-27 (s219) — params unchanged (engine-v17
shipped, same compiler/model pins, `gen_sha 6f9867799d6f`); candidate
section now covers the v19 stack (`engine-v19-topk` promotion
candidate, `engine-v19`, `engine-v19-kvf16`) plus topk/kvf16/parload
with per-dir gate specs (pinned `gen_sha`, simplify allowance, args,
pair CPUs) and paired load ratio; findings updated through s203.
Outputs cleared; all code cells `py_compile`-checked, candidate
skip + spec paths executed locally. Not yet run end-to-end in Colab.
(Previous refresh s187 added the candidate section + findings.)
