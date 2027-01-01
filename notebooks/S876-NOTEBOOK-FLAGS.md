# s876 Colab notebook current-flags refresh (rule 11)

Static update only, $0, no Colab run, no engine change, no
promotion/default flip. Hypotheses: n/a — no bench, probe, or
A/B experiment was run in this row (rule 12 applies to
experiments); the flag-arm hypotheses a future Colab run must
check are pre-written in notebook section 7.

## What changed
- Parameters: `FLAG_ARMS` (default `[]` = shipped defaults,
  residue vs rollback unchanged) + `FLAG_ARM_SPECS` for
  `smallt-exact` (`--smallt exact`, s856/s868, bitwise,
  identity-only at pp128), `r4` (`RATTLE_R4=1`, s848/s854,
  eager duplicate layout at create — explicitly not lazy —
  bitwise), `regime` (`RATTLE_VNNI_TIER=regime`, s857, bitwise,
  forfeits zmm-only R4), `kv-f16`/`kv-q8` (lossy, own pins
  `4a9dee8c4031`/`5fcd83d9c71b`; q8 s778 capacity-only, speed
  kill ctx2048 0.666x [VM EPYC-9D25 t1]).
- Bench cell: contenders carry (argv, env, expected gen_sha);
  flag arms interleaved same rounds, per-contender sha gate
  (lossy arms no longer break the global f32 gate).
- PLD documented copy-only: `--pld on|off`/`--pld-k 2|3` exist
  only in `pld-s862/`/`pld-s865/` (older base; jsonl 1.7234x,
  code 0.9999x [VM t1] s862), not shipped residue, so no
  contender (would confound base diff); `FLAG_ARMS=["pld"]`
  asserts loud instead of silently benching shipped defaults.
- Intro/findings/README reference numbers updated with
  [VM EPYC-9D25 t1] labels; never Colab expectations.

## Validation (local, not Colab)
- `python3 tools/check_notebook.py` PASS: 29 cells, 0 outputs,
  35 candidate specs, parameters exec, all code cells compile.
- Stub-exec of bench cell (fake binary, all 5 arms, ROUNDS=2):
  7 contenders interleaved, per-arm sha gate PASS. Local stub
  only — no engine/Colab numbers claimed.
- `FLAG_ARMS=["pld"]` parameters exec raises the copy-only
  assert as designed.
