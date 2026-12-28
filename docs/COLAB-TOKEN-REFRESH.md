# Colab token refresh procedure (s96)

Docs-only runbook, written 2026-12-28 from the recorded 2026-12-26/27
overnight evidence (`docs/archive/OVERNIGHT-2026-12-26.md`). No live Colab
connection was made for this row and no credential was read, printed,
or stored. This procedure is for the next time an agent actually needs
a Colab runtime; until then it is unexecuted.

## Hard rules (Jon)

1. **No google.com subdomains for Colab** (CLAUDE.md rule 9). Agent
   traffic goes only to the `*.prod.r.colab.dev` runtime proxy
   (exec-state) and `googleapis.com` endpoints. If a tool tries to
   route through a google.com host, stop and switch route — do not
   "just this once" it.
2. **Credentials live in the Secure Vault / custom connector only.**
   Never paste a token in chat, a commit, a notebook cell, a log, or a
   plaintext token file/keyring. This doc names no token values, and
   neither should any report written while following it.
3. **Minimal OAuth scopes.** If a re-consent screen asks for wider
   Cloud/Drive access than the Colab connector already has, stop and
   ask Jon, explaining each scope, instead of accepting.
4. **Prefer in-place paste-in update/status cells** over replacement
   notebooks when a runtime is already warm (Jon, 2026-12-26).
5. Colab is not the proved-build route of record: GitHub Actions is
   (cold proved run 11m41s green, 2026-12-27). A token failure must
   never block proved work — fall back, don't debug auth for hours.

## Hypotheses

Stated before checking them against the overnight record (CLAUDE.md
rule 12). This row runs no bench and no live auth attempt, so the
"experiment" is: does the recorded evidence support a procedure that
separates the two failure layers and never needs a google.com host?

- H1: A `404` on kernels/exec-state from the runtime proxy means the
  **proxy token** expired, not that the runtime died; refreshing via
  the googleapis (MCP) route restores exec without losing runtime
  state (cache intact).
- H2: A `401 invalid credentials` from `list_runtimes` via
  googleapis means the **OAuth access token** (~1 h lifetime) expired
  and automatic refresh is unreliable; recovery needs connector
  re-consent by Jon, not a retry loop.
- H3: One successful post-expiry call does **not** prove persistence:
  refresh can succeed once and fail on the next hour boundary, so the
  procedure must verify on a schedule and keep the GH Actions
  fallback armed rather than declaring auth "fixed".
- H4: Every step of diagnosis + refresh + verification can be done
  over `*.prod.r.colab.dev` + `googleapis.com` only; no step requires
  a google.com subdomain.

## The two token layers (diagnose before refreshing)

| Symptom | Layer | Meaning | First move |
|---|---|---|---|
| `404` kernels / exec-state on `*.prod.r.colab.dev` | Runtime proxy token | Proxy token expired; runtime may still be alive with cache intact | Refresh proxy token via the MCP/googleapis route, then re-probe exec-state |
| `401 invalid credentials` on `list_runtimes` (googleapis) | OAuth access token | ~1 h access token expired; refresh grant not working | Stop retrying; escalate to Jon for connector re-consent (below) |
| Both 404 and 401 | OAuth first | Without a valid OAuth token you cannot refresh the proxy token | Fix OAuth layer first, then re-diagnose the proxy layer |
| Timeout / 5xx, no auth code | Neither (yet) | Network or runtime reclaim; not evidence about tokens | One bounded retry, then treat as runtime loss; do not churn credentials |

Misdiagnosis cost, from the record: at 00:37 IST the 404 was first
read as "runtime died"; the runtime was in fact alive and the cache
intact once the proxy token was refreshed (01:02 IST).

## Procedure

### 0. Preconditions

- A task actually needs Colab (bench numbers labelled `[Colab tN]`,
  or a proved build GH Actions cannot do). Otherwise do not touch
  auth at all.
- Note the wall-clock time (IST) and the exact error + endpoint host
  (host only, never the token) before changing anything. Token
  lifetimes are ~1 h, so "when did it last work" is diagnostic data.

### 1. Probe the OAuth layer (googleapis only)

- Call `list_runtimes` through the Colab OAuth connector / MCP
  googleapis route.
- Success → OAuth layer is fine; go to step 2.
- `401` → go to step 3. Do not loop retries: the record shows
  refresh-not-working 401s persist until re-consent.

### 2. Refresh the proxy token, verify exec-state

- With OAuth valid, re-list/re-assign through the connector so a
  fresh `*.prod.r.colab.dev` proxy token is issued, then probe
  exec-state with a trivial status cell (in-place paste-in cell,
  rule 4 above) before launching real work.
- Verify runtime state survived (e.g. expected cache paths present,
  hashes re-checked) before trusting any warm-cache assumption.
- If exec-state still 404s after a fresh proxy token, treat the
  runtime as reclaimed: assign a new runtime and rebuild state from
  sha-verified assets; do not keep refreshing.

### 3. OAuth re-consent (Jon action, agent prepares)

- Report to Jon in one message: symptom (`401` on `list_runtimes`),
  first-seen time, last-known-good time, and that proved work has
  fallen back to GH Actions meanwhile. No token values, ever.
- Jon re-connects the Colab OAuth connector through the Secure Vault
  flow. Agent checks the consent scopes against rule 3 before Jon
  approves; wider scopes than before = stop and explain.
- After re-consent, repeat step 1, then step 2. Record the
  re-consent time: the next expected expiry boundary is ~1 h later,
  and step 4 applies.

### 4. Persistence check (do not declare victory early)

- Schedule/perform one `list_runtimes` probe shortly after the next
  ~1 h boundary following any refresh or re-consent.
- Probe succeeds → persistence holds for now; keep the fallback
  armed anyway during long runs.
- Probe 401s → refresh is broken again; repeat step 3 once, and if
  it recurs, move the work to GH Actions permanently for that run
  and record auth as the blocker. Do not spend the run debugging
  OAuth.

### 5. Record

- Log times, symptom, layer, action, outcome in the run's write-up
  (overnight log / bench README). Hosts and status codes only — no
  tokens, no credential file paths, no runtime secrets.
- Any `[Colab tN]` numbers produced after a refresh still obey the
  labelling rules in `notebooks/README.md`; a mid-run runtime swap
  invalidates same-session comparisons (ggml ratios only from a
  same-session interleaved run).

## Hypotheses checked

Checked against `docs/archive/OVERNIGHT-2026-12-26.md` only; no live
connection was attempted for this row (no credentials in scope), so
current connector state is explicitly unverified.

| # | Predicted | Measured (recorded evidence) | Verdict | What it changes |
|---|---|---|---|---|
| H1 | 404 = proxy token, runtime alive, refresh via googleapis restores exec + cache | 00:37 IST 404 kernels read as runtime death; 01:02 IST "runtime alive, cache intact (404 was expired proxy token, refreshed via MCP googleapis)" | Held | Diagnosis table above: 404 → refresh proxy first, never assume reclaim |
| H2 | 401 = OAuth ~1 h expiry, refresh unreliable, needs re-consent | 00:37 IST `list_runtimes` 401 "Persistence NOT proven; blocked pending refresh"; 02:30 IST "401 again (1h token, refresh not working)", proved rounds moved to GH Actions | Held | Step 1/3: no retry loops on 401; escalate + fallback immediately |
| H3 | One post-expiry success ≠ persistence | 02:00 IST persistence declared "PROVEN" (list_runtimes OK without re-consent); 02:30 IST 401 again | Held (the naive reading failed) | Step 4 persistence probe after the next hour boundary is mandatory; "connected" is never reported as "token valid" without a probe |
| H4 | Whole procedure fits `*.prod.r.colab.dev` + `googleapis.com` | Recorded route: tunnel/MCP list/assign/exec via proxy + googleapis; the one attempt via a google.com host was declined/blocked and the exec-state route worked instead (23:41 IST) | Held on recorded evidence; live re-verification owed | Procedure contains no google.com step; first live use must confirm the current connector still routes this way before any token work |

## Open items

- Live verification of this procedure against the current connector
  is still owed and needs Jon present for possible re-consent; it is
  deliberately not done here (docs-only row, no credentials).
- If refresh keeps failing at hour boundaries, the durable fix is
  connector-side (working refresh grant) or staying on GH Actions —
  not a longer retry loop in this runbook.
