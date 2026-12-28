# Promotion: engine-v20-residue shipped (s687)

Jon approved 2026-12-28 21:51 IST after s648 speed PASS +
s685 KL PASS. Attn default NOT flipped (attn-exact priced
0.47x decode [VM t1 contended], s685; KL gain only vs
ggml-default pairing, none apples-to-apples).

Evidence: s648 [GH Actions t1 Xeon 6975P-C] paired
residue/v20 pp128 pp 1.0446x / decode 1.0182x, residue/ggml
0.7130/1.0785, identity exact, A/A held (bench-s648/).
s685 [VM t1] residue logits bitwise == v20 all arms, direct
KL 0.0, flips 0 (quality-kl-residue-s685/).

## Hypotheses

Written before verification runs of this promotion.

- HP1 identity: residue check.py ALL PASS [VM t1], gen_sha
  f32/auto `6f9867799d6f`, f16 `4a9dee8c4031`, Paris correct,
  kv boundary cap4095/4096/4097 as in check.py. Why: s648 +
  s685 identity exact on same source; pointer flip changes
  no kernel/default/flag.
- HP2 pointer-only diff: no engine.rt/TU/flag/default change
  in any engine dir; diff is README/STATUS/INDEX/candidate
  README/notebook+README/CI build dir/bench default/
  check_promotion_prep/board/docs only.
- HP3 tools: check_promotion_prep.py ALL PASS with shipped
  pointer = engine-v20-residue, rollback engine-v20-vnni;
  notebook outputs cleared, ENGINE_DIR=engine-v20-residue,
  ENGINE_BIN=engine_residue (rule 11).
- HP4 CI green on PR (python + unproved required gates),
  merge only green; shipped pointer verified on main after
  merge. Rollback = revert promotion PR.

## Hypotheses checked

- HP1 held: build rc0, check.py ALL PASS [VM t1] —
  --vnni off/auto/prefill/decode/all gen_sha
  `6f9867799d6f`, tensors>0 non-off, Paris all modes,
  f16 auto `4a9dee8c4031`. (kv boundary cap4095/4096/4097
  is not in residue check.py; unchanged from v20, s685
  bitwise identity covers numerics.)
- HP2 held: diff pointer/docs only, no engine.rt/TU/flag/
  default change.
- HP3 held: check_promotion_prep.py ALL PASS; notebook
  ENGINE_DIR=engine-v20-residue, ENGINE_BIN=engine_residue,
  outputs cleared (0).
- HP4: CI on promotion PR (see PR); merge only green.
