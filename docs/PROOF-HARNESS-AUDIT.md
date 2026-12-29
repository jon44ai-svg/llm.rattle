# Proof harness audit (s353, 2026-12-27) [VM t1 local runs]

Every proof-adjacent suite, its CI wiring, and its honest
status. None of these is a machine proof; the 5 proved
crates (q4k-asm, q4k-block, q6k-block, matvec-proved,
matvec-q6-proved) are audited separately in
`docs/PROVED-CI-AUDIT.md` (s343). No proof contract weakened.

| suite | origin | CI step | status |
|---|---|---|---|
| proof-repack/harness.py | s173/s306 | python job | tested-not-proved, exhaustive component cases |
| proof-softmax/harness.py | s176/s318 | python job | tested-not-proved, 1054 cases |
| proof-softmax/test_softmax_props.py | s176 | **wired s363**, after numpy install step | full libm-expf mirror; ALL OK, 3.7s [VM t1] |
| proof-rmsnorm/harness.py | s705 (s42+s175) | python job | paper proof PROOF.md + harness 888 cases, worst bound fraction 0.379; not machine-checked, f32 lemmas owed |
| proof-q8quant/test_q8quant_props.py | s174 | **wired here (s353)**, after numpy install step | bounds under hypothesis H; ALL PASS, 13.3s [VM t1] |
| proof-f32/test_f32_lemmas.py | s238 | **wired here (s353)**, after numpy install step | paper+grid lemmas; ALL OK, 20.7s [VM t1]; exp monotonicity is libm-dependent (assumption A2) |
| crates/q8k-quantize | s239/s281 | deliberately absent | skeleton, not compiled/proved; check_proved_ci fails if it leaks into proved job |

Gaps found and closed: q8quant + f32 suites existed but no
CI step ran them (both need numpy, hence placement after
the pinned numpy install; ~34s added to the python job,
inside its 10m timeout). Remaining gaps, unchanged:
producer obligations (machine-check extraction, residual
invariant) unproved; f32 half of q8k-quantize blocked on
upstream spec lemmas (draft `docs/upstream/06-…`).
