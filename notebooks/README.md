# notebooks — Colab benchmarking

## llm-rattle-bench-colab.ipynb

Open it in Colab via File → Open notebook → GitHub →
`jon44ai-svg/llm.rattle` → `notebooks/llm-rattle-bench-colab.ipynb`,
then Runtime → Run all. Free-tier CPU runtime is enough (~2 cores);
no GPU, no secrets, no Drive needed. No badge link (s556): agent
Colab traffic is `*.prod.r.colab.dev` + googleapis.com only
(CLAUDE.md rule 9); no banned host is named as a route here.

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
7. **Bench pp128/gen128** — shipped `engine-v20-residue` vs rollback
   `engine-v20-vnni` (built by the bench cell), interleaved rounds
   (default 5, order rotated), `taskset`-pinned, median tok/s,
   paired residue/rollback ratio, `gen_sha` checked on both.
   Opt-in flag arms (s876): set `FLAG_ARMS` in parameters
   (default `[]`) to add same-binary residue arms interleaved
   in the same rounds — `smallt-exact` (`--smallt exact`
   s856/s868, bitwise, identity-only at pp128), `r4`
   (`RATTLE_R4=1` s848/s854, eager layout not lazy, bitwise),
   `regime` (`RATTLE_VNNI_TIER=regime` s857, bitwise, forfeits
   R4), `kv-f16` / `kv-q8` (`--kv f16|q8`, lossy, own gen_sha
   pins `4a9dee8c4031` / `5fcd83d9c71b`; q8 s778 capacity only,
   speed kill ctx2048). Each arm gated on its own pin; paired
   arm/residue in-session is the claim. PLD (`--pld on|off`
   default off, `--pld-k 1|2|3|adapt`, on=adaptive s873) is
   in shipped residue since s880 (exact verify, bitwise);
   `FLAG_ARMS=["pld"]` prices it (fails loud without
   vnni_pre_ok host).
   Same-binary orig/repack modes are legacy opt-in
   (`BENCH_LEGACY_MODES = True`, off by default). If you set
   `LLAMA_BENCH` to a `llama-bench` binary built/downloaded **in the
   same session**, ggml runs interleaved in the same rounds and ratios
   are reported; otherwise the run is engine-only and no ggml ratio
   may be quoted.
8. **Micro-benches** — `archive/perf-roofline/` (s118) and `archive/perf-dispatch/`
   (s133) if present on the cloned ref; skipped cleanly if not.
9. **v18/v19 candidates (optional, off by default)** — set
   `CANDIDATE_DIRS` in the parameters cell (known dirs listed there
   with verdicts and per-dir gate specs: `engine-v19-kvauto`
   (s314, previous shipped/rollback since s660; shapepolicy +
   opt-in `--kv auto` T=4096, default f32 unchanged; `-auto`
   entry = `--kv auto` at cap256 resolving f32, `-f16` =
   `--kv f16`; exact boundary cap4095/4096/4097 tiny probe
   [VM t1]), `engine-v19-kvauto-decode2` spec retained
   (s413/s414, shipped s660, previous shipped/rollback since s416; quiet paired dec 1.0639x /
   pp 0.9825x vs kvauto [VM t1] s457, gen_sha identical), `engine-v19-shapepolicy`
   (s299, optstrict-kvguard + Q4_K/Q6_K `ne0 % 256` shape policy,
   exact both modes, 21 probe flips) plus `-f16`,
   `engine-v19-optstrict-kvguard`
   (s276+s277, s255 + opt_* strict + kv16 inf/NaN guard) plus `-f16`,
   `engine-v19-full-combine-strict`
   final candidate s255 (s252 combine + GGUF strict, supersedes
   s251/s252) plus `-f16` entry, `engine-v19-full-combine` s252
   plus `-f16`,
   `engine-v19-full-kvflag-parload2-strict` s251 plus `-f16`,
   `engine-v19-full-kvflag-parload2` s246 plus `-f16` entry,
   `engine-v19-full-kvflag-score` s247 plus `-f16`,
   `engine-v18-ggufstrict` s240, `engine-v18-parload2` s229,
   `engine-v19-full-kvflag` s234, `engine-v19-full` s222, `engine-v19-topk` s189,
   `engine-v19` s184, `engine-v19-kvf16` s192,
   i16fix, fusedrope, argmax, simdquant, topk, kvf16, parload,
   fusedgateup, fusedswiglu do-not-ship, ppl tool). Each is built
   unproved (simplify-note count within its spec allowance — 0, or 1
   known note for kvf16/kvflag dirs) and benched paired/interleaved vs the
   shipped engine-v20-vnni contender; paired median pp/decode/load ratios
   `[Colab tN]` are the claim (load ratio is the parload/full-stack
   claim; greedy harness does not measure the top-k temp gain),
   `gen_sha` must match the spec pin (`6f9867799d6f` bit-identical
   incl. kvflag default `--kv f32`, `4a9dee8c4031` kvf16 numerics
   incl. `--kv f16`). `engine-v20-vnni` is the shipped
   default (promoted 2026-12-28 10:44 IST s416, Jon; foreign-C
   VNNI TUs UNPROVED, default `--vnni auto`, opt-in
   `--kv auto` T=4096, s686 auto RAM guard vs MemAvailable;
   paired vs kvauto pp 2.2151x /
   dec 0.9854x [GH Actions t1] runs 52243628725+52248069045).
   `engine-v19-kvauto-decode2` (s660) is previous
   shipped/rollback; `engine-v19-kvauto` (s428) before it.
10. **Findings summary** — through s660 (decode2 promotion;
    s433/s457/s547, kvauto promotion s428, bench-fair6 s455) plus 2026-12-27 waves (v19 stack
    s184/s189/s192/s222/s234, top-k s154/s182/s193, i16 s181, KV
    s149/s150/s163/s188/s203, parload s202, roofline/dispatch, asm
    blocker, speculative NO-GO, nulls, perplexity), all **[VM t1]**
    context, not Colab expectations.
11. **Proved crates (optional, off by default)** — pointer to the
    `proved` job in `.github/workflows/ci.yml`; `jobs=2` on free tier.
12. **Results summary** — a markdown table labelled `[Colab t1]` /
    `[Colab t2]` (residue, vnni-rollback, paired ratio, ggml ratios
    only if same-session; plus candidate ratios when run), ready to
    paste into a kanban note or report.
13. **OpenWebUI side-by-side chats** (`RUN_OPENWEBUI = True` default;
    set False for bench-only Run all) — `tools/openwebui_shim.py`
    serves `llm.rattle-residue` + `llm.rattle-vnni-rollback` as
    OpenAI models on :8080 (fallback port if busy; startup
    failures print rc + log tail, s694); OpenWebUI is
    pip-installed at runtime in Colab only (uv-managed
    Python 3.12 venv on a 3.13 kernel, s712; not vendored;
    check its licence) on :8081 (fallback likewise) and
    the cell prints the Colab proxy URL. In OpenWebUI: New Chat →
    model selector → add second model → both engines answer one
    prompt side by side. Honest limits: engine is one-shot (every
    message pays load+prefill, history flattened, streaming is
    post-hoc chunks, requests serialize on 2 vCPU); temp 0 gives
    identical words (bitwise), compare speed/feel. Stop cell at
    the end terminates both processes.

## Labelling rules

Every number carries machine + threads: `[Colab t1]` here. **Never
compare Colab absolutes to [VM], [GH Actions], or phone numbers.**
Reference, different machines (do not compare absolutes):
v20 paired vs kvauto pp 2.2151x / dec 0.9854x **[GH Actions
t1]**; vs ggml stratum-dependent — Xeon pp 0.6686 / dec 1.097,
EPYC pp 0.8584 / dec 0.6512 **[GH Actions t1]**; residue
bitwise == v20, KL 0.0 (s685), shipped s687, rollback
`engine-v20-vnni`. Colab e2e residue s688 [Colab t1] exists;
OpenWebUI section not yet run in Colab by an agent — Jon is
the tester there.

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

Last refresh: 2027-01-01 (s876) — current opt-in flags
(smallt/R4/regime/q8) as `FLAG_ARMS` paired arms, PLD copy-only
note, per-arm gen_sha gates, findings through s868; 29 cells,
35 specs, outputs cleared, static + stub validation only, not
run in Colab (see `S876-NOTEBOOK-FLAGS.md`). Previous
2026-12-29 (s712) — OpenWebUI uv py3.12 venv
on Colab 3.13 kernel; previous (s694) — startup fix
(fallback ports, proxy-bypassing health checks, log tails);
previous (s693) — OpenWebUI side-by-side section 13
(shim + runtime pip install, both engines), bench contenders
residue vs vnni-rollback paired (orig/repack legacy opt-in),
summary plain gen_sha + paired ratio + current reference,
check_notebook extended + shim CI check; 29 cells, 35 specs,
outputs cleared, not run in Colab by Jewel. Previous (s556) — static decode2 update only,
no Colab connection, no banned-host route: badge removed from
notebook + README, decode2 named first in intro/section 9/
findings/example `CANDIDATE_DIRS`, s433 + s547 evidence added
[VM t1] paired, stale archive/bench-fair5 pin comment fixed; spec count
unchanged 35 specs, candidates off, shipped kvauto, outputs
cleared. See `S556-DECODE2-STATIC.md`. Previous (s434) — static validate/update only,
no Colab connection: contender relabelled v17 -> shipped kvauto
(out_bin changed at s428 promotion; ratios were mislabelled),
reference numbers to bench-fair6 s455, decode2 spec added
(f32 only, simplify_max 1, load-threads 2; 35 specs total),
findings through s457. See `S434-STATIC-VALIDATE.md`.
(s334) — prep gate
`tools/check_notebook.py` wired into CI python job: outputs
cleared, code cells compile, parameters cell execs, 34 specs
dirs/pins validated; notebook still not run in Colab.
(s323) — kvauto specs added:
`engine-v19-kvauto` (s314) default + `-auto` (`--kv auto`,
cap256 < T4096 resolves f32) both pin `6f9867799d6f`, `-f16`
pins `4a9dee8c4031`; simplify_max 1, `--load-threads 2`,
cpus 2; 34 specs total); example trio now kvauto; above-T
identity remains s314's tiny-probe boundary gate, not this
harness. (s311) — shapepolicy spec added:
`engine-v19-shapepolicy` (s299) both `--kv` modes
(`6f9867799d6f` / `4a9dee8c4031`, simplify_max 1,
`--load-threads 2`, cpus 2; 31 specs total then); example pair then
shapepolicy; optstrict quiet bench complete (s296 dec paired
1.033 f32 / 0.954 f16 [VM t1]). (s287) — optstrict-kvguard spec added:
`engine-v19-optstrict-kvguard` (s276+s277) both `--kv` modes
(`6f9867799d6f` / `4a9dee8c4031`, simplify_max 1,
`--load-threads 2`, cpus 2; 29 specs total then); kv16 guard cost
then unpriced, quiet bench then owed (done s296). (s260) — combine-strict final spec added:
`engine-v19-full-combine-strict` (s255) both `--kv` modes
(`6f9867799d6f` / `4a9dee8c4031`, simplify_max 1,
`--load-threads 2`, cpus 2); example pair now combine-strict;
findings through s255. (s256) — combine/strict specs added:
`engine-v19-full-combine` (s252) and
`engine-v19-full-kvflag-parload2-strict` (s251), each both `--kv`
modes (`6f9867799d6f` / `4a9dee8c4031`, simplify_max 1,
`--load-threads 2`, cpus 2); example `CANDIDATE_DIRS` now the
combine pair; findings through s252. (s253) — final candidate specs added:
parload2 (s246, supersedes s234) + score (s247), each both `--kv`
modes, ggufstrict (s240), parload2 standalone (s229); findings
through s247. (s241) — params unchanged (engine-v17
shipped, same compiler/model pins, `gen_sha 6f9867799d6f`); candidate
section now also covers `engine-v19-full` (s222: topk stack + parload
+ P0 guards, bit-identical, load-threads 2 / 2 CPUs) and
`engine-v19-full-kvflag` (s234) in both modes — default `--kv f32`
bit-identical and the `-f16` spec entry (`--kv f16`, kvf16 sha),
each with the 1 known `attn_head_prefill_simd_f16` simplify-note
allowance; findings updated through s234. Outputs cleared; all code
cells `py_compile`-checked, candidate skip + spec paths executed
locally with stub engines. Not yet run end-to-end in Colab.
(Previous refreshes: s219 v19 stack candidates, s187 candidate
section + findings.)

## Final audit (s347, 2026-12-27)

`python3 tools/check_notebook.py` PASS: 25 cells, 0 outputs,
35 candidate specs, dirs+pins OK, shipped pointer
`engine-v20-vnni` (s416; audit text updated s434/s660/s416), candidates off by default; `check_links` 0
broken. CI python job runs the notebook check (s334) and the
unproved job builds `engine-v19-kvauto-decode2` build-only (s333/s660).
**Still not run end-to-end in Colab** — no [Colab tN] numbers
exist; that run (decode2 candidate first, then kvauto trio,
gen_sha pins, same-session ggml only for ratios) is the
remaining notebook gate (s556 static pass does not close it;
s660 promotion did not run it — Colab status in STATUS.md).

## s648 reference (2026-12-28)
Bench method added: `bench-s648/` fair suite [GH Actions t1]
(v20 vs residue vs ggml, stratified shapes). Reference
paired pp128 residue/v20 1.0446 pp / 1.0182 decode,
v20/ggml 0.6793/1.0555 [GH Actions t1 Xeon 6975P-C];
notebook ENGINE_DIR was shipped `engine-v20-vnni` then;
s687 promotion flipped it to `engine-v20-residue`
(ENGINE_BIN=engine_residue), outputs cleared, no [Colab]
numbers from this suite.
