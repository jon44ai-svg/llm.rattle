# CI audit final3 — llm.rattle (2026-12-27 late, s354) [VM static audit + local runs]

Scope: `.github/workflows/ci.yml` after lean7 (s332–s343),
superseding final2 (s319) where they differ. Jobs/triggers/
timeouts/pins unchanged: python + unproved required on
push/PR, proved dispatch/schedule-only, all actions
SHA-pinned, no secrets, compiler sha256-verified.

## s319 gaps: status

1. Proved dispatch-only — **unchanged, accepted**; drift
   gate `tools/check_proved_ci.py` now in python job (s343).
2. Colab notebook never executed — **unchanged**; prep
   gate `tools/check_notebook.py` now in python job (s334:
   25 cells, 0 outputs, 34 specs). Validates, does not run.
3. Engine candidates no CI build — **closed** (s333):
   unproved job builds `engine-v19-kvauto`, simplify
   notes ≤1 gate, build-only (no model in CI).
4. Foreign VNNI speed [VM t1] only — unchanged; CI step
   is exactness-or-skip.
5. Numpy only in last python step — still true; new
   numpy suites must sit after it (s353 does).

## Newly wired here (s353/s354)

- `tools/check_promotion_prep.py` (s335) was unwired;
  now a python-job step. Asserts shipped pointer still
  v17, candidate pins f32 `6f9867799d6f` / f16
  `4a9dee8c4031`. ALL PASS locally [VM t1].
- proof-q8quant + proof-f32 suites wired after the numpy
  step (~34s [VM t1]); see `docs/PROOF-HARNESS-AUDIT.md`.
- Every `tools/check_*.py` is now referenced in ci.yml
  (producers in unproved, rest in python) — verified by
  grep inventory this audit.

Remaining accepted gaps: proved-on-push, Colab execution,
candidate runtime gates in CI (no model), cold-load and
long-ctx speed (memory-blocked locally, s336).
