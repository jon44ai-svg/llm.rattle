# OpenWebUI shim startup fix (s694)

Jo 2026-12-29 00:21 IST pasted from Colab section 13:

```text
RuntimeError: shim did not start on :8080
```

The old cell hid the actual cause: shim stdout/stderr went to a
PIPE nobody read, health checks used `urllib.request` (which
honours proxy env vars, so a localhost check can be proxied),
port 8080 was assumed free, a previous shim/OpenWebUI process
handle was overwritten without stopping it, and a stale clone
missing `tools/openwebui_shim.py` produced the same opaque error.

## Hypotheses

Written before the fix runs.

- H1 diagnosis: the failure is one of {stale clone missing shim,
  :8080 already occupied, localhost health check proxied, shim
  exited early} — the fixed cell must distinguish all four in
  its output instead of one opaque RuntimeError. Pass line:
  simulated occupied-:8080 + bogus HTTP_PROXY run starts the
  shim on a fallback port and health-checks it directly;
  simulated early-exit shim raises with rc + log tail;
  missing shim file asserts with the rerun-clone-cell remedy.
- H2 no regression: `check_notebook` + `check_openwebui_shim`
  green; shim still serves both model ids, chat, post-hoc SSE,
  404/400 (fake engine, CI). Engine/bench/gen_sha untouched.
- H3 OpenWebUI cell: same treatment (log file + tail on
  failure, direct http.client health check, NO_PROXY for
  localhost, fallback port, sys.executable -m pip). Real
  Colab e2e remains Jo's test; not claimed by Jewel.

## What landed

- Notebook section 13 shim cell rewritten: previous
  shim/OpenWebUI processes terminated on re-run (no orphans),
  `free_port(8080)` fallback if busy, health check via
  `http.client` (bypasses proxy env; `urllib` honoured it),
  `NO_PROXY`/`no_proxy` pinned for localhost, shim output to
  `openwebui-shim.log` in the work dir, failure raises with
  port + rc + last health error + log tail. Missing shim file
  (stale clone) asserts with the rerun-clone-cell remedy;
  missing binaries/model assert likewise. `sys.executable`
  instead of bare `python3`.
- OpenWebUI cell same treatment: `sys.executable -m pip`,
  console-script check, `free_port(8081, exclude={shim_port})`,
  `OPENAI_API_BASE_URL` follows the actual shim port,
  `openwebui.log` + tail on failure, proxy URL uses the
  actual webui port. Stop cell waits/kills.
- `tools/openwebui_shim.py`: validates `--gguf` and model
  binaries are files at startup (clear error in the log
  instead of first-request 502), daemon threads +
  allow-reuse-address server.
- Gates: `check_notebook` needles for the new startup
  markers; `check_openwebui_shim` fake gguf is a real file;
  notebooks/README synced (rule 11).

## Hypotheses checked

- H1 held [VM simulation, fake engines]: with :8080 occupied
  and `HTTP_PROXY=http://127.0.0.1:9` (bogus), cell 26 started
  the shim on :8081, `/v1/models` 200 with both ids; re-running
  the cell stopped the previous shim and came up healthy
  again; stop cell terminated it. Missing shim file asserted
  with the clone/update remedy. Early-exit shim (rc=3) raised
  RuntimeError containing rc, log path, and the log tail.
  Which of the four causes bit Jo's Colab run is still
  unknown - the old cell destroyed that evidence; the new
  cell names it if it recurs.
- H2 held: `check_notebook` 29 cells/35 specs OK,
  `check_openwebui_shim` models/chat/stream/errors OK,
  `check_links` 479 md/0 broken. No engine/bench/gen_sha
  files touched.
- H3 partial: OpenWebUI cell code path reviewed + syntax
  compiled; pip install + real OpenWebUI + Colab proxy not
  run by Jewel. Jo retests in Colab: reload notebook from
  GitHub main, rerun clone/update cell + section 13 (or Run
  all).
