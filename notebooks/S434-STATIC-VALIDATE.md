# s434 — Colab notebook static validate/update (2026-12-28)

Static only: no Colab session, no google.com connection, notebook
not executed. Outputs remain cleared; no [Colab tN] numbers exist.

## Hypotheses (pre-registered)

1. Params already point at shipped `engine-v19-kvauto` (s428
   promotion) but section 9 still labels the contender "v17" —
   a mislabel, since `out_bin` is now the kvauto binary.
2. Reference numbers are stale (archive/bench-fair5, engine-v17) vs the
   s455 baseline bench-fair6 (kvauto paired vs ggml 0.5382 pp /
   0.7734 decode [VM t1]).
3. `engine-v19-kvauto-decode2` (s457: decode 1.0639x paired,
   prefill 0.9825x, gen_sha identical [VM t1] quiet) has no
   candidate spec; adding an f32-only spec (simplify_max=1 per
   its build.log's 1 simplify note, `--load-threads 2`, cpus 2,
   matching kvauto) keeps `tools/check_notebook.py` green at
   35 specs. No `-f16` entry: decode2 f16 gen_sha is unverified,
   not invented.
4. Static validation (check_notebook + py_compile of all code
   cells + outputs-cleared assert) is sufficient for this row;
   the end-to-end Colab run remains a separate manual gate.

## Changes (notebooks/ only)

- Contender relabelled v17 -> shipped kvauto in params comments,
  section 9 heading/body, candidate code (pair key, ratios,
  print), and results-summary cell. Ratio semantics unchanged:
  candidate / shipped, paired interleaved.
- Reference numbers updated to bench-fair6 s455 in intro,
  results cell, and README labelling section (fair5 kept as
  history in findings). Absolutes flagged steal-affected;
  paired ratios are the quote.
- decode2 candidate spec + comment + README entry; spec count
  34 -> 35. Candidates still OFF by default.
- Findings cell: s428 promotion, s455 baseline, s457 decode2.
- README refresh line + audit note for s434.

## Hypotheses checked

(Filled after validation run below.)

1. CONFIRMED: params were kvauto; section 9/code/results still
   said v17. Relabelled shipped kvauto (remaining v17 mentions
   are historical: rollback pointer, ggufstrict base, i16 wrap).
2. CONFIRMED: fair5/v17 numbers replaced by fair6 s455 paired
   0.5382/0.7734 [VM t1] in intro, results cell, README.
3. CONFIRMED: decode2 f32 spec added; check_notebook PASS at
   35 specs (it failed first on stale README count, as expected,
   then passed after README update). No f16 entry invented.
4. CONFIRMED: `python3 tools/check_notebook.py` PASS (25 cells,
   0 outputs, 35 candidate specs, dirs+pins OK); all code cells
   py_compile; execution_count all None. No network/Colab used.
   End-to-end Colab run still owed (manual, [Colab tN] label).
