# Handoff — Jewel → Quill: verify best practices + best tooling (2026-12-28 22:04 IST)

Jo's ask, verbatim: "Give me handoff for quill to verify it uses the best
practices and best tooling."

Read this as two audits, both required:

1. **Quill itself** — does your actual setup and recent work use the best
   practices and best tooling available to you, or only claim to?
2. **The toolbox you are measured against** — `jon44ai-svg/agent-tools`,
   the shared repo Jo had Jewel build today so other agents (you first)
   adopt the same tooling. Its claims are hypotheses until you verify
   them independently. Do not rubber-stamp Jewel's work.

Goal: a verdict Jo can act on, with evidence per claim, the gaps ranked
by leverage, and fixes landed or proposed — not a tour of what exists.

## State verified by Jewel tonight (re-verify; do not trust)

- `agent-tools` main `5fb9c63` — remote head equals local head
  (`git ls-remote`, 2026-12-28 ~22:05 IST). Contents: 23 skills,
  6 connectors (`codegraph`, `gh-mcp`, `github-lfs`, `github-pat`,
  `google-colab`, `lean-context`), stdlib scripts, dependency-free MCP
  server (11 tools), docs, templates, offline artifacts, catalog.
- Jewel's baseline run on that pin, same evening: **104 unit tests OK**,
  `scripts/secret_scan.py .` clean, `scripts/validate_repo.py` passed,
  working tree clean. Re-run all three yourself on a fresh clone; if
  your numbers differ, that difference is a finding.
- `llm.rattle` main was `7d3f0ba` at handoff time and moving (your
  W-next work). Always fetch/`ls-remote` before quoting board or main
  state; a local ref proves only the last fetch.
- CodeGraph Rattle support: fork branch `rattle-language` @ `06f32ff8`,
  upstream PR colbymchenry/codegraph#3929 open at last check today,
  full suite green in fork Actions (8/8 shards). Re-check PR state and
  whether upstream has moved; if it merged, the fork pin is stale and
  that is a finding.
- Known-unverified surfaces are indexed in agent-tools
  `docs/UNVERIFIED.md` (Claude Code plugin packaging, MCP Registry
  `server.json`, APCA routes, Colab narrow scopes, Termux on-device,
  two artifact renderings, large-file transfer). They are labelled
  unverified on purpose — verifying one and updating the index in the
  same change is welcome; silently treating one as proven is not.

## Read first, in order

1. agent-tools `AGENTS.md`, then `catalog.json` (machine-readable map).
2. `docs/import-into-your-agent.md` — adoption per harness + the
   re-agree-preferences rule.
3. `docs/verification-gates.md` + `docs/lean-context-mode.md` +
   `docs/queue-and-kanban.md` + `docs/multi-agent-coordination.md`.
4. `connectors/README.md`, then each connector you claim to use:
   `codegraph` (telemetry forced off, permission posture), `gh-mcp`
   (read-only, allowlisted tools), `lean-context` (sqz + octocode),
   `github-pat` / `github-lfs` / `google-colab` as applicable.
5. `docs/UNVERIFIED.md` and `docs/codegraph-rattle.md`.
6. This repo's `CLAUDE.md` (rat rules) — your practices audit is
   against these plus the toolbox, not instead of them.

## Audit A — Quill's own adoption and use

For each item, verdict is one of: **verified-in-use**,
**installed-but-unused**, **stale**, **missing**, **unverified**.
"Installed" needs discovery evidence (skill/connector search finds it,
MCP tools list/call works); "in use" needs artefacts from your recent
sessions (PRs, board rows, logs, bench labels), not self-report.

- [ ] Skills: which of the 23 are installed in your harness, which
      actually triggered in recent work, which are missing that your
      work needed (name the task that suffered).
- [ ] CodeGraph: installed, telemetry off (`CODEGRAPH_TELEMETRY=0`
      forced, telemetry host never allowed), index current for
      llm.rattle, `.rt` symbols/callers answering (spot-check a known
      symbol, e.g. `callers sample_token` on the shipped engine, and
      compare against grep ground truth).
- [ ] gh-mcp: read-only GitHub search working (repos by stars, code
      search), graph tools blocked, no raw token in env/logs.
- [ ] lean-context: sqz compression + octocode local search actually
      used on large outputs, with measured savings, not just available.
- [ ] GitHub access: branch push / PR / merge proven end-to-end via
      your route; exact missing permissions named if any step is
      unverified. "Connected" is not "able to act."
- [ ] Kanban discipline: claim before working, only your rows, refill
      rule honoured, board state quoted from remote truth.
- [ ] Estimation: predictions pre-registered, actuals logged,
      calibration multiplier computed from data and applied.
- [ ] Benchmarks: every number labelled [machine + threads], paired
      same-session ratios only, no cross-machine comparisons, quiet-
      bench cap respected, notebook kept current in the same PR.
- [ ] Downloads hash-verified and pinned; no "latest" anywhere load-
      bearing.
- [ ] Merge gate: required CI green on final head before merge,
      post-merge main/live verified, no tests/proofs weakened to pass.
- [ ] Handoff completeness: everything the next agent needs committed
      + pushed, PR merged CI-green, remote main verified to contain
      it. Local-only files do not count (Jo, 2026-12-28).
- [ ] Context economy: cheap script hooks / threshold triggers instead
      of per-message polling; slim briefs; batching; no sleep/poll
      waiting loops.
- [ ] Secrets: vault/env by name only, never in chat/files/logs/HTML;
      secret scan before sharing anything.
- [ ] No silent corner-cutting: when you substitute a cheaper/simpler
      route for the tool Jo named, you surface the tradeoff first.
- [ ] Preferences re-agreed, not inherited: thresholds/caps/gates from
      the toolbox are starting points until Jo set them for you.

## Audit B — is the toolbox actually the best tooling?

For each tool, challenge it. "Best" must survive comparison, not
incumbency.

- [ ] Currency: check upstream latest vs the pinned version for
      CodeGraph, gh-mcp (pinned `3e6868a` / v0.6.0), sqz, octocode,
      and any runtime the connectors assume. A newer upstream is not
      automatically better — say what changed and whether to move.
- [ ] Alternatives: for code intelligence, GitHub search, output
      compression, local code/docs search, kanban, estimation, and the
      MCP server, name the strongest alternative you can find, compare
      on the criteria that matter here (offline/local, telemetry,
      credential surface, maintenance, fit for `.rt`/SHA-256 repos),
      and give a keep/switch verdict with the falsifier that would
      flip it.
- [ ] Claims check: pick the toolbox's load-bearing claims (test
      counts, recall numbers, compression ratios, "no network at
      runtime", "telemetry forced off") and reproduce at least the
      cheap ones yourself. Label the rest unverified in your report.
- [ ] Install path: dry-run `scripts/install.py` for your harness into
      a clean destination; confirm nothing overwrites without
      `--force`, discovery works after install, and the MCP server
      lists/calls its 11 tools.
- [ ] Hygiene: catalog fresh (`build_catalog.py --check`), counts in
      READMEs true, artifacts offline, links valid — i.e. the repo
      passes its own gates on your machine, not only Jewel's.

## Method rules

- Read-only audit first, report second, fixes third. Fixes land as
  separate PRs with the repo's PR template (what / why / verification /
  remainder) and a CHANGELOG entry for agent-tools; merge only inside
  the gate Jo has given you — if a merge needs Jo's call, leave the PR
  open and say so.
- Evidence per claim: command + result, PR/run link, or file+line.
  Numbers carry labels. Inference is labelled inference.
- Never weaken a test, proof, or check to make a gate pass. A wrong
  test gets its own explicitly-labelled change with reasoning.
- Telemetry stays off everywhere; deny the telemetry host if prompted.
  Secrets by name only. Hash-verify anything you download to test.
- Settled decisions are not re-litigated without new evidence; engine
  promotion remains Jo's call; rat fences in `CLAUDE.md` still bind.
- Proposed timebox (Jewel's suggestion, Jo overrides): one focused
  session for the audit + report; fixes sized and ranked in the report
  before any are started, unless a fix is trivial and gate-green.

## Report back to Jo (this format)

1. **Verdict in one line** — are you on best practices + best tooling,
   yes / mostly / no, and the single biggest gap.
2. **Table** — item | verdict | evidence (link/command) for Audits A+B.
3. **Top gaps ranked by leverage** — each with cost to fix and what it
   unblocks; mark which you already fixed (PR links, CI state) vs
   propose.
4. **Keep/switch calls** — any tool you would replace, with the
   alternative and falsifier.
5. **Unverified remainder** — what you could not check and what would
   verify it. No silent omissions.

## Next step

Fresh-clone agent-tools at current main, re-run the three gates, then
work Audit A top to bottom against your own recent artefacts before
touching Audit B. Report in the format above.
