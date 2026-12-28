# OpenWebUI side-by-side + bench summary fix (s693/s196)

Jon 2026-12-28 23:37 IST: "Do OpenWebUI notebook now" +
"Also fix this" (bench summary quoting orig/repack contenders,
list-repr gen_sha, stale decode2/kvauto/fair6 reference).

## Hypotheses

Written in kanban claim + notebook section 7 before runs.

- H1 shim: `/v1/models` + chat returns Paris greedy temp0 via
  one-shot engine subprocess for BOTH residue and rollback,
  identical text (bitwise). Load paid per request.
- H2 bench identity: residue and vnni-rollback pp128/gen128
  gen_sha both `6f9867799d6f`.
- H3 summary: plain gen_sha, paired residue/rollback ratio,
  current reference (v20 vs kvauto 2.2151x/0.9854x and
  stratum vs ggml [GH Actions t1], residue KL 0.0 s685).
- H4 notebook gates: check_notebook + shim check green in CI,
  outputs cleared. Colab e2e NOT claimed by Jewel; Jon tests
  in Colab (section 13 prints proxy URL + side-by-side steps).

## What landed

- `tools/openwebui_shim.py` — stdlib OpenAI shim, models
  `llm.rattle-residue` / `llm.rattle-vnni-rollback`, serialized
  requests, post-hoc SSE streaming labelled, multi-turn
  flattened, temp/top_k/seed/max_tokens passed to engine CLI.
- `tools/check_openwebui_shim.py` — fake-engine CI gate
  (models/chat/stream/errors), wired into CI python job.
- Notebook section 13: build rollback if missing, start shim
  :8080, `pip install open-webui` at runtime in Colab only
  (not vendored, licence noted), launch :8081 with
  `OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1`,
  `WEBUI_AUTH=False`, print Colab proxy URL, side-by-side
  instructions, stop cell. `RUN_OPENWEBUI=True` default,
  False = bench-only.
- Bench section 7: contenders residue vs vnni-rollback paired
  interleaved; orig/repack legacy opt-in
  `BENCH_LEGACY_MODES=False`. QA cell uses shipped default
  path. Summary: plain gen_sha, paired ratio row, ggml rows
  only same-session, current reference, stale intro fixed
  (residue shipped s687, vnni rollback, decode2 history).
- `tools/check_notebook.py` extended (s196): OpenWebUI
  markers, rollback pin, legacy off, no list-repr/stale
  reference, shim compiles. README synced (rule 11).

## Hypotheses checked

- H1 held [VM, contended loadavg ~3.35]: both models via
  shim answered "The capital of France is **Paris**." temp0
  max32; wall 10.27s residue / 9.27s rollback of which engine
  total_s ~2.0s — per-message load dominates, as documented.
  Fake-engine CI check: models/chat/stream/404/400 OK.
- H2 held [VM t1 contended, 1 round identity only, absolutes
  unquotable]: residue pp 29.33 / dec 6.85, rollback
  pp 29.52 / dec 7.61 tok/s, gen_sha `6f9867799d6f` both.
  No speed claim from this; paired Colab rounds are Jon's run.
- H3 held: summary cell executed with the quoted Colab
  numbers relabelled residue/rollback prints plain
  `gen_sha=6f9867799d6f`, paired 1.030x pp / 1.011x decode
  rows, current reference line.
- H4: check_notebook 29 cells/35 specs OK, check_links 0
  broken locally; CI result in PR. OpenWebUI in real Colab:
  not run by Jewel — remains Jon's test, named in notebook.
