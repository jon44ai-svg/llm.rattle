# Final gates audit (s362–s364, 2026-12-27) [VM t1 local runs]

Consolidated re-audit after lean8; supersedes nothing —
`docs/CI-AUDIT-FINAL3-2026-12-27.md` (s354),
`docs/PROOF-HARNESS-AUDIT.md` (s353) and the s347 notebook
audit in `notebooks/README.md` remain the detail records.

## s362 CI gates final

- Inventory: all 10 `tools/check_*.py` referenced exactly
  once in `.github/workflows/ci.yml` (producers in unproved,
  rest in python); 16 `uses:` all SHA-pinned; 0 `secrets.`
  refs; jobs python + unproved on push/PR, proved
  dispatch/schedule-only.
- Local PASS [VM t1]: check_notebook, check_proved_ci,
  check_promotion_prep, check_links (205 md / 55 links /
  0 broken), check_dispatch (auto 5/5 decode
  avx-vnni-256 / prefill avx512-vnni-512),
  check_tokenizer_compare, check_transforms 30/30.
  check_fuzz / check_qa / check_producers not re-run here;
  they ran green in CI on the lean8 merges.
- Accepted gaps unchanged: proved-on-push, Colab
  execution, candidate runtime gates (no model in CI),
  cold-load and long-ctx speed (memory-blocked, s336).

## s363 proof final

- Gap found and closed: full `proof-softmax/
  test_softmax_props.py` (s176, numpy + libm expf) was
  unwired — only its stdlib reduced harness ran. Now wired
  into the python job after the pinned numpy install,
  beside q8quant + f32 (s353). ALL OK locally, 3.7s
  [VM t1]; step total ~38s, inside the 10m timeout.
- Harnesses re-run PASS [VM t1]: proof-repack exhaustive
  1,376,832 + Q4 2,560 + Q6 1,280; proof-softmax 1,054;
  proof-rmsnorm 407. All tested-not-proved; the 5 proved
  crates unchanged (check_proved_ci PASS, q8k-quantize
  skeleton still excluded). No contract weakened.
- Remaining: producer obligations unproved; s175 rmsnorm
  proof unverified/unmerged; q8k-quantize f32 half blocked
  on upstream spec lemmas.

## s364 notebook final2

- `check_notebook` PASS: 25 cells, 0 outputs, 34 candidate
  specs, dirs+pins OK, shipped pointer `engine-v17`,
  candidates off by default. Rule-11 state current: no
  engine/compiler/model/bench-method change since s347, so
  no notebook edit owed.
- **Still not run end-to-end in Colab** — no [Colab tN]
  numbers exist. That run (kvauto trio first, gen_sha
  pins, same-session ggml only for ratios) remains the
  notebook gate; prep validation does not substitute.
