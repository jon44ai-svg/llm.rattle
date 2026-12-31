# Bench hybrid extraction Phase 5 — archive move (s733)

Jon approved Phases 4+5 2026-12-31 00:35 IST. Plan: Layer 3 option 2 of
the 2026-12-28 hybrid extraction plan — move `archive/` bulk to a
`llm.rattle-results` repo, leave `archive/INDEX.md` mapping each dir to
its results-repo path + engine commit pin, history preserved on a copy,
never rewritten in llm.rattle. Phase 4 (bench-harness 1.0.0 vendored,
s731) is done; harness code untouched here.

## Pain measured first (2026-12-31, main bf2056f, before any move)

- `archive/`: 277 dirs + README, 4,328 tracked files, 54,812,741 bytes
  working tree — 82% of the repo's 5,249 tracked files and 81% of its
  67.3 MB tracked bytes. (2026-12-28 baseline was 277 dirs / 4,317
  files / 62 MB on disk; remeasured here.)
- Search noise: `grep -r -l gen_sha` over the tree hits 912 files in
  4.28 s; excluding `archive/` it hits 254 files in 0.23 s — the archive
  makes a common search ~18x slower and adds 658 noise files.
- Clone: GitHub reports repo size 19,742 KB; local packs total
  13.51 MiB. Transfer is not the pain (~10 s at the VM's ~2 MiB/s
  egress cap); checkout of 5,249 files and every full-tree search /
  agent context scan paying for 4,328 evidence files is.
- Reference scan (outside `archive/`, tracked text): 783 occurrences of
  `archive/<entry>` in 117 files, 228 distinct existing entries
  referenced. By category: docs/STATUS 649 occ / 56 files, kanban 32,
  bench manifests/results 25 / 15 files, notebooks 16 / 4 files,
  tools/scripts 16 / 6 files, CI workflows 5 / 3 files. Only 6 are
  relative markdown links (all in docs/INDEX.md); the rest are
  documentary mentions that `archive/INDEX.md` resolves.

Verdict: pain is measured and real (search/checkout/context, not clone
bytes), so the Layer 3 gate is met on evidence, not speculation.

## Hypotheses

- Destination verification: results-repo `archive/` tree at its filtered
  HEAD will match the source manifest exactly — 4,328 files, every
  path+sha256 equal, 0 missing/extra — before anything is removed here.
- Keep-set sufficiency: with the 19 functional dirs below kept, CI
  python gates (check_transforms, check_dispatch, check_links,
  check_notebook, archive-manifest tests) and bench/harness tests
  (27/27 incl. test_fair6_paths) stay green with no harness/engine/
  kernel/proof/shipped diff.
- Slimming: tracked files drop from 5,249 to ~1,370 (archive keeps
  442 files + INDEX/README), and `grep -r -l gen_sha` drops to roughly
  the 254-file / sub-second class measured above.
- Upload cost: history replay is 21 archive-touching commits, 346
  distinct trees, ~55 MB of inline tree content via the Git Data API
  (this repo is sha256 object format; git push to GitHub is not the
  transport here) — order 1-3 minutes at the ~2 MiB/s cap, one pass,
  no retries expected. git-filter-repo is not installed and downloads
  are fenced, so the filtered copy is built by replaying each
  archive-touching commit's `archive/` tree with original
  message/author/committer (filter-repo-equivalent result, verified by
  archive tree hash equality).

## Keep-set (functional references; everything else moves)

Kept in llm.rattle (19 dirs, 442 files, 5.46 MB) because live code,
CI, manifests or tests read them by path:

| dir | referenced by |
|---|---|
| engine-v19 | bench.yml build, bench-fair6 manifest pin, test_fair6_paths |
| perf-prefill-diet2-s709 | bench-s709.yml executes transform.py + manifest |
| perf-dispatch-integrate | tools/check_dispatch.py (CI) |
| engine-v15 | engine-v17 transform.py + check.py (CI check_transforms) |
| engine-v19-shapepolicy | engine-v19-kvauto transform.py (CI check_transforms) |
| engine-threaded2, engine-v19-full-combine-strict, handoffs | tools/check_threadpool_audit.py (+ docs/INDEX link) |
| bench-decode2 | tools/final_report.py |
| engine-v18-ppl | bench-perplexity corpus_gate.py + run.sh |
| bench-s520-pp256, bench-s521-pp1024 | bench-s648 manifest ids_file pins |
| quality-kl | kl_parity.py in engine-v20-btile/stack/stack-gen, perf-attn-fma-s715, quality-kl-f16-s639, quality-kl-residue-s685 (ggml_ids.txt) |
| phone-s553-termux-build, perf-neon, phone-s554-pinning-prep, bench-s180-phone-pinning, phone-s555-bench-harness | phone-pack-s707 manifest src pins |
| manifests | archive-move audit trail (CLAUDE rule 13) |

Moved to llm.rattle-results (258 dirs, ~3,885 files, ~49.3 MB): every
other archive dir. The full archive (including keep-set dirs, so the
results copy is complete) is preserved there at identical `archive/`
paths; llm.rattle keeps its functional copies. Notebook candidate
specs + micro-bench steps (off by default / guarded) are repointed at
a lazy llm.rattle-results clone in the same PR (CLAUDE rule 11);
3 docs/INDEX.md links to moved dirs become results-repo URLs.
Kept dirs' own transform.py lineage inputs that moved (e.g.
archive/engine-v19/transform.py reading v18 stages) are evidence;
resurrect via the results repo per archive/INDEX.md.

## Hypotheses checked

- Destination verification: BLOCKED remotely, PASS locally. Creating
  `jon44ai-svg/llm.rattle-results` via the API returned 403
  "Resource not accessible by personal access token" (llm.rattle is
  public, so the results repo should be public too; the PAT can write
  contents/PRs here but cannot create repos). The filtered copy is
  built and verified locally: 21 commits, HEAD b427c23e, archive tree
  cdfc39d9 identical to source, full manifest comparison 4,328/4,328
  files path+mode+size+sha256 equal, 0 missing/extra/diff. Nothing
  was removed from llm.rattle — removal waits for a verified remote
  copy, per the phase gate.
- Keep-set sufficiency: not yet testable (no removal); baseline on
  this branch: bench/harness 27/27 tests OK, check_links 0 broken
  (525 md files). The keep-set table above is the removal contract.
- Slimming: not yet; projected tracked files 5,249 -> ~1,370 once
  the 258 move dirs (3,885 files, 49.3 MB) are removed.
- Upload cost: not yet incurred. Ready to run: replay 21 commits /
  346 distinct trees / ~55 MB inline tree content via Git Data API
  as soon as the empty public repo exists (Jon creates it; ~1 min),
  then re-verify remote manifest before any removal PR.

Safe subset shipped in this PR: pain measurement, keep-set contract,
archive/INDEX.md full move map (258 move / 19 keep + README, source
pin bf2056f), kanban s733 blocked on repo creation. Notebook/docs
repointing and archive removal deliberately NOT done until the
destination exists and verifies.

## Completion (s737, 2026-12-31 — renumbered from archive s733, id
collision with Qwen4 s733)

Jon created the empty public `jon44ai-svg/llm.rattle-results`
2026-12-31 08:26 IST. Upload: 21 filtered commits / 367 trees
replayed via Git Data API with inline tree content (all blobs
UTF-8 text), 62.4 MB sent in 253 s on one keep-alive connection
(~0.25 MB/s effective incl. request overhead, under the ~2 MiB/s
egress cap; no retries). A placeholder init commit (empty repos
reject tree creation, 409) was force-replaced by the filtered
HEAD `fa82d8a26f8fd1f4c5ee0c94f6b1799177a9cf09b1fb7abfc3c857d90c2d2634`;
commit SHAs match local filtered history until 327df52, whose
replay dropped a non-tree header, so descendants differ — trees
are the verified invariant.

- Destination verification: PASS remotely before any removal.
  Recursive tree listing vs local filtered HEAD: 4,328/4,328
  files, path+mode+size+blob-sha (sha256-format blob id) equal,
  0 missing/extra/diff, not truncated; content sha256 spot-check
  equal on 7 files incl. the 3 largest.
- Removal: 257 move dirs / 3,878 files removed here; 20 keep dirs
  + README + INDEX (451 archive files) remain. Keep-set amendment
  during PR CI: archive/qwen4-synth-s115 (7 files) is read live by
  qwen4-synth-gate/check.py + engine-qwen4 (added after the
  measurement pin), so it stays; INDEX row updated move->keep. Notebook candidate
  specs + micro-bench steps resolve moved dirs via lazy
  llm.rattle-results clone (`archive_path`, candidates still off
  by default); 3 docs/INDEX.md links to moved dirs are now
  results-repo URLs; `tools/check_notebook.py` accepts a spec dir
  absent here only if it is a `move` row in archive/INDEX.md.
- Slimming measured (main d5972e3 before -> removal tree):
  tracked files 5,421 (d5972e3) -> 1,546 (incl. PR #447 additions); tracked bytes 69,629,613 ->
  20,283,268; `grep -r -l gen_sha` 928 files / 3.23 s -> 357
  files / 0.97 s (same worktree, warm cache both).
- Hypotheses checked: destination exact (pass), keep-set
  sufficiency and slimming as recorded above; upload cost
  62.4 MB / 253 s vs 1-3 min estimated — slower per byte than
  estimated (request overhead on 367 trees), still one pass.
