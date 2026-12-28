# CI audit final2 — llm.rattle (2026-12-27 evening, s319) [VM static audit + local runs]

Scope: `.github/workflows/ci.yml` as of lean20 (after s317/s318
steps), superseding the s293 audit where they differ. No dispatch
run from here; GH Actions green is the coordinator's merge gate.

## Jobs (unchanged shape, all required where they run)

| job | trigger | timeout | gate |
|---|---|---|---|
| python | push main + PR | 10m | required, no model/compiler |
| unproved | push/PR (+dispatch input) | 20m | required since 2026-12-27 |
| proved | dispatch/schedule only | 60m | never on push (cold 11m41s) |

Weekly schedule keeps compiler/Bazel caches inside 7-day eviction;
compiler pin sha256-verified, artifact expiry 2027-03-24 noted in
file. All 16 `uses:` pinned by full SHA. Permissions contents:read
(+ actions:read for cross-repo artifact). No secrets.

## Coverage inventory

- Every `tools/check_*.py` (7: transforms, fuzz, qa, dispatch,
  links, tokenizer_compare, producers) is referenced exactly once;
  producers runs in unproved (needs compiler), rest in python.
- Proof harnesses in python job: proof-repack (s306) and now
  proof-softmax (s318, 1054 cases, stdlib-only, engine needles).
  Both labelled tested-not-proved; full suites stay local.
- s317 foreign VNNI prototype: exact-only step in python job,
  SKIP-clean without AVX512-VNNI (most runners), bench local only.
  Compile is `-march=x86-64-v2` + target attributes, so the step
  itself cannot SIGILL on a plain runner.
- Proved job runs all 5 proved binaries + oracle checks (the old
  CI-AUDIT P1 is closed in-tree); unproved builds q4k/q6k crates,
  engine-synth, tokenizer encode/decode, GGUF parser, producers.

## Remaining gaps (accepted, not fixed here)

1. Proved job dispatch/schedule-only: a proof-breaking PR merges
   green on push gates; caught at next dispatch/weekly schedule.
2. Colab notebook never executed end-to-end (rule 11 keeps it
   current, nothing runs it).
3. Engine candidates (combine-strict/optstrict/shapepolicy) have
   no CI build step; exactness gates are local + transforms check.
   Adding one candidate build to unproved is the cheapest close.
4. Foreign VNNI bench numbers are [VM t1] only; CI proves
   exactness-or-skip, never speed.
5. Python job installs numpy+gguf only in its last step; new
   harnesses must stay stdlib-only or move after that step (s318
   is stdlib-only by design).

## Local verification for this change [VM t1]

`proof-softmax/harness.py` 1054 cases PASS (~0.2s);
`perf-vnni-decode` exact-only PASS (oracle + boundary bad=0);
ci.yml YAML parses; `tools/check_links.py` PASS (see commit).
