# [GH Actions] Evaluation + setup — 2026-12-27

Workflow: `.github/workflows/ci.yml`. Status: **written, not yet run**
(coordinator publishes; first `workflow_dispatch` is the measurement).
No secrets are used anywhere; the only token is the workflow's own
`GITHUB_TOKEN` with `contents: read` (+ `actions: read` in the Rattle
jobs). All actions are pinned by commit SHA (versions in comments;
SHAs resolved via the GitHub API 2026-12-27).

## Verdict up front

| Job | Gate? | Trigger | Expected time | Confidence |
|---|---|---|---|---|
| `python` | yes, required | push/PR/schedule/dispatch | ~1 min | high — same commands pass on the VM |
| `unproved` | experimental (`continue-on-error`) | push/PR/schedule/dispatch | ~2–4 min if compiler download works | builds/diffs validated on VM; **cross-repo artifact download unproven** |
| `proved` | experimental (`continue-on-error`) | dispatch/schedule only | cold unknown, est. 10–30 min; warm est. 2–6 min | recipe mirrors Colab/Open Rattle CI; **cold time unmeasured** |

GitHub Actions is worth it for the Python gate immediately, very
likely worth it for unproved builds, and is a plausible Colab backup
for proved builds pending one cold measurement. It does not replace
the VM (interactive iteration, real-model runs) or Colab (proved
builds today, until the dispatch proves otherwise).

## Runner facts that drive this

- `llm.rattle` is public, so standard runners are free/unlimited;
  `ubuntu-24.04` = 4 vCPU, 16 GB RAM, 14 GB SSD. That is 2× the free
  Colab CPU (2 vCPU, 12 GiB) the proved builds have run on, and the
  VM is 1.5 shared vCPU / 6 GiB — Actions is the biggest free box we
  have, just not persistent or interactive.
- Job limit 6 h; cache 10 GB/repo, entries evicted after 7 days
  without access. Hence the weekly `schedule` run: it keeps the
  compiler + Bazel caches alive and re-checks the pinned artifact.
- Bench numbers from Actions runners are **not** comparable to
  [VM]/[Colab 2-core]/phone numbers (shared, variable CPUs). CI here
  is a correctness/proof gate, never a perf source. Label any number
  that escapes as [GH Actions].

## Job 1: python (required gate)

No model, no compiler, stdlib only. Python pinned to 3.12 (VM is
3.12.3; `tokenizer/encode` embeds unicodedata 15.0 tables and its
diff checks them, so a newer Python could fail it legitimately).

- `qa-bench` scorer tests (12) + `bench.py --self-test`
- `loader/gguf/test_gguf_ref.py` (synthetic GGUF, rejection cases)
- `tokenizer` toy-BPE tests (8)
- kernel oracle self-tests: `kernels/q4k-block/oracle.py`,
  `crates/q6k-block/oracle.py --selftest`

All pass on the VM (2026-12-27); total local runtime ~9 s, so the job
is checkout + setup-python bound (~1 min). This is the one job that
should be a required status check from day one.

## Job 2: unproved Rattle builds (experimental)

Builds with `--unproved -O3` against the Open Rattle stdlib and runs
every self-checking, model-free diff in the repo:

- crates `q4k-asm` / `q4k-block` / `q6k-block` `check` + Python
  oracle `--check` (checksums -5480483 / -13529861)
- `engine-synth/check.py` (synthetic GGUF end-to-end vs f64 oracle,
  incl. rejection controls)
- `tokenizer/encode` + `tokenizer/decode` `check_diff.py`
- `loader/gguf-rattle/check_diff.py` (Rattle parser vs Python parser)

The exact build commands were run on the VM before writing the
workflow (each build ~3.5 s, all diffs pass). The local `build.sh`
files can't be reused — they hardcode `~/workspace/...` paths — so
the workflow inlines the same shape repo-relative. One fragility
found: `tokenizer/encode/check_diff.py` finds `toy_bpe` via a
tier0-layout relative path (`../../llm.rattle/tokenizer`); the
workflow sets `PYTHONPATH` so it works regardless of layout.

### The compiler question (the whole risk of this job)

> **s743 supersession (2027-01-01): upstream `openrattleorg/rattle`
> was wiped empty** (API 409, main 404; final pod run 53057834595
> failed fetching it). Fallback (1) below is now the mechanism:
> compiler zips + library/proved tarballs are vendored sha256-pinned
> on llm.rattle release `openrattle-vendor-2027-01-01`, fetched by
> `tools/fetch_openrattle.sh`; no workflow/pod/notebook fetches
> upstream (`tools/check_openrattle_vendor.py` gate). Detail:
> `docs/OPENRATTLE-VENDOR-S743.md`. The history below is kept as
> provenance.

Provenance, verified 2026-12-27:

- Source: `openrattleorg/rattle`, commit
  `01736db1beb1a38876fbae7bb98eecb1c5528c08` (the checkout already on
  the VM). Its `bootstrap.yml` uploads the compiler as artifact
  `rattle-<full-sha>` with 90-day retention.
- The artifact for our commit exists: run `51664004893`, artifact id
  `17819559034`, 47,030,547 B zip — byte-size identical to the zip
  already on the VM — created 2026-12-25, **expires 2027-03-24**.
  Binary inside: 112,814,256 B, sha256
  `42eebc1404734ae66549a4876db684bc986e8d9477edba310efeea11983106bf`
  (two independent downloads on the VM were byte-identical).
- There are **no GitHub Releases** in openrattleorg/rattle, so there
  is no public release-asset URL for the compiler. (Their
  `tools/install/install.sh` expects releases; none published yet.)

Open question: workflow artifacts are not public downloads.
`actions/download-artifact` documents cross-repo download as needing
a PAT with `actions:read` on the target repo, and Open Rattle's own
`.github/scripts/rattle_compiler.py` notes "GitHub gives artifacts
only to a login". Whether this repo's `GITHUB_TOKEN` counts as a
login with read access to a *public* repo's artifacts is exactly
what the first dispatch measures. The job is `continue-on-error`
until then, caches the compiler under
`rattle-compiler-<commit>-<sha256>` after the first success, and
verifies the sha256 on every run before executing it.

If the download fails, fallbacks in preference order (each needs a
Jon/coordinator decision; none wired up):

1. **Mirror the compiler zip as a release asset of `llm.rattle`**
   (47 MB, public download, no secret, no expiry; sha256 still
   verified in-workflow). Check Open Rattle's license terms for
   redistribution first (repo `LICENSE`/`NOTICE`; compiler is
   Apache-2.0-flavoured upstream, but confirm before publishing).
   This also removes the 2027-03-24 expiry cliff.
2. **Fine-grained PAT secret** scoped to `openrattleorg/rattle`
   `actions:read` only. Works, but Jon's rule is credentials via
   Secure Vault, minimized scopes — a repo secret is a new
   credential surface for a public artifact; only if (1) is blocked.
3. Skip Rattle jobs in CI; keep Python gate + Colab/VM. Loses the
   regression net for `.rt` changes between Colab rounds.

Note the expiry even on success: after 2027-03-24 the artifact is
gone and only the Actions cache (7-day eviction, kept warm by the
weekly schedule) holds the compiler. Bumping the pin to a newer
Open Rattle commit is a 3-value change in the workflow `env:` block
(commit, run id, sha256) — but only to a compiler verified the same
way (download twice, compare bytes), per the existing rule.

## Job 3: proved Bazel builds (experimental, dispatch/schedule)

Recipe mirrors the Colab proved runs and Open Rattle's own
`prove-crates.yml`:

- checkout Open Rattle at the pinned commit, install the verified
  compiler at `rattle/build/rattle` (that is where `rattle/BUILD.bazel`
  expects it), `bazelbuild/setup-bazelisk` (Bazel itself is pinned by
  their `.bazelversion`, 9.3.1);
- stage this repo's `crates/{q4k-asm,q4k-block,q6k-block}` over
  `rattle/examples/<crate>` (only `BUILD.bazel`, `src`, `specs`,
  `proofs`), so CI proves llm.rattle's copy, not a stale sync;
- `bazel --batch build --jobs=4 //examples/q4k-asm //examples/q4k-block
  //examples/q6k-block`, then run each binary's `check` + oracle
  `--check` (proved asm path, not the reference body);
- Bazel disk + repository caches in `actions/cache`, keyed
  `bazel-<compiler-commit>-<hashFiles('crates/**')>` with
  restore-keys fallback to the newest cache for the same compiler,
  so crate-only changes reuse the stdlib/logic proof artifacts.

Feasibility estimate: the first Bazel build checks the logic +
stdlib, ~5 min on 12 cores per Open Rattle's README; Colab's proved
hello took 1904 s cold at `--jobs=2` on 2 vCPU. A 4-vCPU runner at
`--jobs=4` should land a cold 3-crate build in roughly 10–30 min —
inside the <30 min criterion, but not by a proven margin, and the
14 GB disk is the other risk (the Colab resume-cache archive was
2.1 GB; the job frees the usual runner bloat first and prints cache
sizes). Warm runs should be a few minutes. That is why this job is
dispatch/schedule-only and non-blocking until measured: **if the
cold dispatch exceeds ~30 min or OOMs, keep it schedule-only as a
weekly proof audit and keep Colab as the proved-build path; if it
lands under ~15 min warm, consider gating crate changes on it.**

## What wins vs Colab / VM

- **vs VM:** free 4 vCPU/16 GB vs 1.5 shared vCPU/6 GiB; runs on
  every push without the VM being awake; clean-room checkout catches
  "works because of a file only on the VM" (it already caught the
  `toy_bpe` path assumption). Loses: no interactivity, no real
  396 MB model runs worth doing, bench numbers meaningless.
- **vs Colab:** no runtime assignment/expiry, no cache-archive
  restore dance, 2× CPU, result attached to the commit/PR. Loses:
  Colab proved builds work *today*; Actions proved is unmeasured,
  and the compiler-download question may force the release-mirror
  fallback. Colab also remains the place for long interactive
  proof-fix rounds.
- **Net:** Actions = always-on regression/proof gate. Colab =
  interactive proved-build workbench until the dispatch verdict.
  VM = iteration + real-model benches. Phone/PC numbers stay the
  only perf truth.

## Flip to gate (after first dispatch)

1. Dispatch with defaults (`unproved` + `proved` on). Read the job
   summaries: compiler download verdict, cache hit/miss, Bazel cold
   time + cache sizes.
2. If `unproved` is green: delete its `continue-on-error: true`,
   make `python` + `unproved` required checks. Re-dispatch once to
   confirm the compiler cache path (second run should be cache-hit).
3. If `proved` cold < 30 min: keep schedule + dispatch; consider
   adding it to push with a `crates/**` path filter only after a
   warm run is also measured. If ≥ 30 min: schedule-only, note the
   measured time here.
4. If the compiler download failed: pick fallback 1 or 2 above;
   do not leave a permanently-red experimental job — either fix the
   fetch or delete the Rattle jobs and keep the Python gate.
5. Record measured times in this file (label [GH Actions]) and
   update the verdict table. "Done" = a green run on the published
   workflow, not this file existing.

### Compiler pin upgrade 2026-12-30 (s718)

Jon approved upgrading the pin to Open Rattle `f7dca19eebf4b7552fce66cf3fc13e86b7353dfb`
(bootstrap run `52413661487`, from-source twice-build same-bytes + program tests green).
Both artifacts downloaded on VM: zips 47,372,122 B, sha256
`0c3edb1f5ad166ee91f61259c4a0402b739f9278fe1e67f439f23f16e677f089` /
`7d104655f0dc3edba5ea9ddd7abfb0c512e1851ce5638ea47286af1c6f6b36d5` (match workflow digests),
binaries byte-identical (`cmp` clean), 113,667,728 B, sha256
`680a05129b9535e0a71407317dc286086079c952e94710550fd55dba609840d5`, static-pie x86-64.
Local gates: unproved hello PASS; engine-v20-residue build + check.py ALL PASS
(gen_sha `6f9867799d6f` all VNNI modes, f16 `4a9dee8c4031`, Paris all modes).
`ci.yml` + `bench.yml` bumped together; historical bench-sNNN workflows keep the
old pin (evidence). Colab notebook still downloads the 2026-12-27 release zip
(old compiler) until a new release asset is cut — its OPENRATTLE_COMMIT must
match that zip, so it is intentionally not bumped here.
