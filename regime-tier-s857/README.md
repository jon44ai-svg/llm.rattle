# s857 per-regime VNNI tier pick: decode ymm vs zmm, prefill zmm

s752 (merged, PR #484) added the AVX-VNNI ymm tier to both residue
TUs; auto still picks zmm everywhere. Its paired pricing left one
open question: ymm/auto decode median 1.018x (range 0.928-1.090,
host speed doubled mid-bench) while pp was 0.704x. If decode
really prefers ymm (bandwidth-bound; narrower dpbusd may clock /
port better) while prefill clearly prefers zmm (compute-bound,
B-lanes), a per-regime pick — decode ymm, prefill zmm — could beat
auto-zmm on decode at no prefill cost.

Method: paired forced-tier pricing first, no code change.
`RATTLE_VNNI_TIER=ymm` vs `=zmm` (both `--vnni all`), pp128 /
gen256 (longer decode than s752's gen128 to tighten the ratio),
interleaved rotating order x9 rounds, taskset cpu3, bench flock,
gen_sha asserted every run, Paris both modes. pp and decode are
timed separately in each run, so the forced runs price each regime
independently; the regime composite is pp(zmm) + dec(ymm).

Gate (Jo): implement flag/default only if decode ymm/zmm paired
median >= 1.02x exact; else kill-record, no code change. If kept:
`RATTLE_VNNI_TIER=regime` opt-in flag (decode TU ymm, prefill TU
zmm; unsupported tier in either TU falls back as today), default
auto unchanged — flipping the default is a promotion call, not
this row. Then re-bench regime vs zmm paired to verify the
composite in one process. Foreign-C UNPROVED (same class as
s752); no Quill/KV/qwen4/proved/promotion. Note: s848 R4 decode
is zmm-only and default-off, so regime+ymm would not take it.

## Hypotheses

Written before any build/bench of this row. Host [VM EPYC-9D25
t1] has both avx_vnni and avx512_vnni; absolutes on this shared
VM are steal-affected, paired medians are the claim.

- H1 identity [VM EPYC-9D25 t1]: gen_sha exactly `6f9867799d6f`
  in ymm-forced, zmm-forced (and regime, if implemented) modes,
  Paris in each. Why: s752 proved per-lane integers/epilogue
  association identical across tiers; regime only mixes which TU
  uses which tier.
- H2 decode [VM EPYC-9D25 t1]: paired ymm/zmm decode median
  0.99-1.04x, i.e. s752's 1.018x was roughly real but the 1.02
  keep line is genuinely uncertain. Why: decode is bandwidth-
  bound, ymm already saturates it (s752 H3 failed upward); any
  edge is clock/port second-order, not width.
- H3 prefill [VM EPYC-9D25 t1]: paired ymm/zmm pp median
  0.65-0.80x (s752: 0.704x). Prefill stays zmm regardless of H2;
  a regime composite must show pp ~1.00x vs zmm.
- H4 composite, only if H2 >= 1.02 and flag implemented:
  regime/zmm paired pp 0.98-1.02x and decode within ~0.01 of
  the H2 ymm/zmm median. Falsifier: pp < 0.98 (tier mixing has
  a hidden cost, e.g. repack layout) or decode edge vanishes
  in-process => revert flag, kill-record.

## Hypotheses checked

Phase 1 forced-tier x9 and phase 2 regime-vs-zmm x9, pp128/
gen256, taskset cpu3, bench flock (results*.txt/json). Host
speed drifted up through phase 1 (loadavg 1.24->2.60, absolutes
~1.5x by phase 2) — absolutes unquotable, paired medians claim.

- H1 identity: **held.** gen128 gen_sha `6f9867799d6f` exact
  ymm and zmm; gen256 sha `f4af38b3e0c9` identical every run
  all modes (ymm/zmm/regime); Paris all modes.
- H2 decode: **held, clears keep line.** ymm/zmm decode median
  **1.0289x** (range 0.9139-1.2421, wins 6/9) [VM EPYC-9D25
  t1] >= 1.02 gate, inside predicted 0.99-1.04. Noisy, so the
  flag is opt-in only; default flip needs a quieter confirm.
- H3 prefill: **held.** ymm/zmm pp median **0.6984x** (0.4781-
  0.8540, wins 0/9), in predicted 0.65-0.80. Prefill stays zmm.
- H4 composite: **held.** Implemented `RATTLE_VNNI_TIER=regime`
  (decode TU ymm w/ zmm fallback, prefill TU zmm w/ ymm
  fallback; auto default unchanged). regime/zmm paired pp
  **1.0023x** (0.8014 outlier, else 0.9702-1.0255), decode
  **1.0371x** (0.9783-1.0806, wins 7/9) — pp cost nil, decode
  edge reproduced in-process, slightly above phase-1 median.

Verdict: KEEP regime as opt-in flag. No default change / no
promotion (Jo's call; wants quiet-host or real AVX-VNNI-host
confirm first, and regime decode forfeits s848 R4 zmm path).
UNPROVED foreign C, same class as s752.
