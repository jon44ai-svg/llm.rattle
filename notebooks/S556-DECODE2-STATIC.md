# s556 — Colab notebook decode2 update (static, 2026-12-28)

Retry (2026-12-28): hypotheses below were written by the prior
attempt before its static validation and left uncommitted; this
retry re-verified every claim independently and ran the checker
before committing. Static only: no Colab session, no google.com connection (CLAUDE.md
rule 9: live Colab only via `*.prod.r.colab.dev` + googleapis.com),
notebook not executed, outputs stay cleared, no [Colab tN] numbers.
Disjoint scope: `notebooks/` only. decode2 is NOT promoted here —
promotion is Jon's call (s547 checklist); shipped stays
`engine-v19-kvauto` (s428).

## Hypotheses

1. The decode2 candidate spec already exists (s434: f32-only,
   sha `6f9867799d6f`, simplify_max 1, `--load-threads 2`, cpus 2,
   35 specs total) and needs no spec change; what lags is prose:
   section 9 never names decode2, the `CANDIDATE_DIRS` example
   still shows the kvauto trio, and findings stop at s457.
   Expected: prose-only notebook diff, spec count stays 35.
2. Post-s434 evidence belongs in findings/README, labelled
   [VM t1] paired, never as Colab expectations: s433
   decode2/ggml paired 0.5736 pp / 0.8124 decode (load ramped,
   paired only) and s547 promotion checklist (decision-ready,
   break-even 0.18 gen/pp, pointer-flip list). If either number
   cannot be sourced from board/STATUS/docs already in tree, it
   is omitted rather than invented.
3. A google.com host survives in the notebook + README Colab
   badge (`colab.research.google.com`), violating the
   no-google.com surface for this row. Removing the badge (open
   via File -> Open notebook -> GitHub instead) leaves zero
   google.com hosts/links in the notebook and README (this doc
   naming the banned host as text is not a route); the only
   Colab routes named are `*.prod.r.colab.dev` + googleapis.com.
4. Stale pin comment: `EXPECTED_GEN_SHA` comment still cites
   archive/bench-fair5; current reference is bench-fair6 (s455) with
   decode2 gen_sha identical (s457). Comment-only fix, pin value
   unchanged.
5. Static validation without executing notebook code (text
   inspection: outputs empty, execution_count null, candidates
   off by default, shipped pointer kvauto, decode2 spec present
   once, no google.com) is sufficient for this row; the
   end-to-end Colab run and `tools/check_notebook.py` in CI
   remain the execution gates. A green static pass must not be
   reported as "run in Colab".

## Changes (notebooks/ only)

- `llm-rattle-bench-colab.ipynb`: badge cell replaced with
  File -> Open notebook -> GitHub instructions (no banned-host
  link; routes named `*.prod.r.colab.dev` + googleapis.com);
  intro + section 9 + findings name decode2 first with s457 /
  s433 / s547 evidence [VM t1] paired, NOT shipped; params
  decode2 comment updated, `CANDIDATE_DIRS` example now
  `["engine-v19-kvauto-decode2"]`, stale archive/bench-fair5 pin comment
  -> bench-fair6/decode2. No spec/pin/default changes:
  `ENGINE_DIR=engine-v19-kvauto`, `CANDIDATE_DIRS=[]`, outputs
  cleared.
- `README.md`: badge removed, same decode2/s433/s547 updates,
  labelling reference adds decode2/ggml paired, last-refresh
  s556 (35 specs), remaining gate now decode2-first Colab run.
- This file. Nothing outside `notebooks/` touched.

## Hypotheses checked

| # | Predicted | Measured (static, no execution) | Verdict | What it changes |
|---|---|---|---|---|
| H1 | spec exists, prose lags, count stays 35 | decode2 spec present exactly once (f32, simplify_max 1, load-threads 2, cpus 2); section 9/example/findings updated prose-only; README still 35 specs (9+2+1+1+2+17+1+1+1 by construction) | held | no spec churn; decode2 is first candidate everywhere |
| H2 | s433 0.5736/0.8124 + s547 checklist sourced in-tree | both from board/docs (s433 done note, s547 checklist); added labelled [VM t1] paired, load-ramped caveat kept | held | findings current through s547; no Colab expectation set |
| H3 | badge is the banned-host surface; removal -> zero hosts/links in notebook+README | notebook+README banned-host string count 0/0 after badge removal (this doc names it as text only) | held | open via GitHub menu; agent route unchanged rule 9 |
| H4 | fair5 comment stale, pin unchanged | notebook archive/bench-fair5 count 0; pin still `6f9867799d6f` | held | comment matches fair6/decode2 evidence |
| H5 | static text validation suffices; Colab run + CI checker remain gates | retry re-verified: 25 cells, 0 outputs, all execution_count null, 11 code cells compile, shipped kvauto, candidates off; `python3 tools/check_notebook.py` green locally: "35 candidate specs, dirs+pins OK; not run in Colab" (params cell only, no network) | held | NOT run in Colab; no [Colab tN] numbers; CI python job re-runs same checker on merge |

Net: notebook is decode2-current and banned-host-free as
committed text. Remaining gate unchanged: one end-to-end Colab
run, decode2 candidate first, labelled [Colab tN], ggml ratio
only if same-session interleaved. Promotion still Jon's call.
