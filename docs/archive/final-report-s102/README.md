# s102 — final report template/generator (dry-run)

Goal: at wrap (07:30 IST for Jewel; s102 title says 07:00 IST) produce
the final report mechanically from repo truth — `STATUS.md`,
`.kanban/items.jsonl` (last line per id wins), `bench-fair6/` and
`archive/bench-decode2/` `results.json` — instead of hand-copying numbers.
Generator: `tools/final_report.py` (stdlib only, read-only inputs).
Dry-run output: `DRYRUN.md` in this dir. This is NOT the final
report: board/STATUS will move before wrap; re-run then and fill the
human placeholders (verdict, promotion decision — Jon's call).

Template sections emitted: header/provenance (git HEAD, generated-at,
input paths), shipped engine + north-star gap [VM t1], bench-fair6
table (recomputed medians + paired ratios, load caveat), archive/bench-decode2
candidate table (recomputed, labelled not-shipped), board counts +
doing/blocked + most-recent done, STATUS.md top sections verbatim,
hypotheses-checked pointer, decisions/next-steps placeholders,
missing-input warnings. Every speed number labelled [VM t1]; paired
ratios quoted over absolutes when loadavg 1m >= 2.0.

## Hypotheses

Written before implementing/running the generator (Jon rule 12,
reinforced 2026-12-28 00:45 IST). Baseline at HEAD `67b6ad5`:
independent recount 424 done / 23 todo / 5 doing / 6 blocked,
458 ids total.

- H1 board [repo]: generator counts equal the independent
  last-line-wins recount above (424/23/5/6, total 458), doing =
  s99-s103 (quill), blocked includes s155/s175/s196/s209. Why:
  same parsing rule as `tools/kanban_status.py`.
- H2 bench-fair6 [VM t1]: recomputing medians/paired ratios from
  `runs[]` reproduces `summary.txt` exactly: A 65.75/30.55,
  B 65.84/29.41, C ggml 120.17/39.50 tok/s; paired A/C pp 0.5382,
  decode 0.7734; A/B 0.9952/0.9958. Why: summary was computed
  from the same runs.
- H3 archive/bench-decode2 [VM t1]: recomputation reproduces its
  `summary.txt`: shipped 67.80/31.90, decode2 66.43/33.74 tok/s;
  paired pp 0.9825, decode 1.0639. Why: same runs, AB/BA rounds.
- H4 identity [VM t1]: both benches show single gen_sha
  `6f9867799d6f` across timed runs and Paris verify true/true.
  Why: pinned in both bench READMEs.
- H5 safety [repo]: dry-run writes only new files under
  `tools/` + `docs/final-report-s102/`; `STATUS.md` and
  `.kanban/` untouched (git status proves it); output banner
  says DRY-RUN and promotion is a Jon-decision placeholder,
  never auto-promoted. Generator refuses `--out STATUS.md`
  or any `.kanban/` path.
- H6 robustness [repo]: missing/malformed input produces an
  explicit MISSING warning section (no crash, no invented
  numbers); `--strict` then exits nonzero. Verified by
  `--self-test` fixtures, not by deleting real inputs.

## Hypotheses checked

Dry-run: `python3 tools/final_report.py --self-test` OK, then
`--strict --out docs/final-report-s102/DRYRUN.md` (0 warnings).
Hypotheses committed first as `4999ab6`, before any generator run.

| # | predicted | measured | verdict | changes |
|---|---|---|---|---|
| H1 | 424/23/5/6, total 458, doing s99-s103 | exactly that in DRYRUN.md; blocked s38/s42/s155/s175/s196/s209 | held | board section quotable; rule 7 no refill (todo 23 > 10) |
| H2 | fair6 A 65.75/30.55 B 65.84/29.41 C 120.17/39.50, A/C 0.5382/0.7734 [VM t1] | recomputed identical; load 1.48-2.54 steal caveat emitted | held | north star not reached: ggml 1.86x pp / 1.29x decode paired-inverse [VM t1] |
| H3 | decode2 shipped 67.80/31.90, cand 66.43/33.74, paired 0.9825/1.0639 [VM t1] | recomputed identical, load 0.94-1.06 quiet | held | candidate +6.4% decode / -1.8% pp stays Jon-decision placeholder |
| H4 | single gen_sha 6f9867799d6f, Paris true/true both | exactly that, both benches | held | identity gate in report |
| H5 | only new files; STATUS/.kanban untouched; guard refuses STATUS.md | git status: only tools/final_report.py + DRYRUN.md new; guard exit 1 with refusal | held | safe to re-run at wrap with --final --out <new path> |
| H6 | missing input -> MISSING warning, --strict nonzero | self-test fixture (no decode2) asserts MISSING + medians/paired/last-line-wins | held | wrap run uses --strict so gaps cannot pass silently |

Wrap usage: `python3 tools/final_report.py --final --strict
--generated-at '<IST timestamp>' --out docs/FINAL-REPORT-<date>.md`,
then fill Decisions placeholders by hand. DRYRUN.md numbers are
as of HEAD 4999ab6 and will be stale by wrap — that is expected.
