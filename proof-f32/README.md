# proof-f32 — s238: f32 spec lemmas (draft)

Lemma surface for machine-checking the Q8_K quantizer (s174) and
softmax order preservation (s176), extraction step 1 of
`docs/PRODUCER-OBLIGATIONS.md`. **Proved on paper from the IEEE-754
binary32 model and grid/property-tested; NOT machine-checked in
Rattle.** No proved crate touched, no contract weakened.

- `LEMMAS.md` — L1 `to_bits` field decomposition + integer-window
  mantissa extraction `[2^23, 2^24)`; L2 spacing-1 / monotone
  rounding; L3 `nearest_int` = round-half-even on `[-128, 128]`
  (sharp domain `(-2^22-1/2, 2^22-1/2)`, `+127.5→128` vs
  `-127.5→-128` asymmetry, inf/NaN unspecified); L4 div/mul/add/sub
  rounding (relative `2^-24` normal, absolute `2^-150` subnormal,
  overflow threshold); L5 exp monotonicity A2 stated as a required
  core lemma — Near32 accuracy alone does not imply it (tolerance
  intervals overlap for close inputs), so softmax order stays
  conditional until it lands upstream. §7 is the upstream ask draft.
- `test_f32_lemmas.py` — exact-rational oracles: decomposition
  52,854 cases, `nearest_int` 363,684 cases incl. sharp endpoints,
  div/mul/add/sub 120k cases across normal/subnormal/overflow
  regimes, exp monotonicity grid 491,521 pts + 220k adjacent bit
  patterns (libm `expf`; real Rattle exp grid is s176). Output in
  `run.txt`. Run: `python3 -I proof-f32/test_f32_lemmas.py`
  (~12 s CPU [VM t1], longer under contention).
