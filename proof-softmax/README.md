# proof-softmax — s176

Softmax bounds / monotonicity / max-subtraction stability for
engine-v17 attention + sampler softmax and the s45 reference.

- `PROOF.md` — exact-real theorems; f32 proof conditional on exp
  assumptions A1 (range/specials, from core Near32 spec) and A2
  (monotonicity, tested not spec-implied); extremes policy table
  (engine silently NaNs on all-`-inf` / `+inf` / NaN / scores below
  sentinel-104, reference rejects); Rattle-proof blockers.
  **Not machine-checked** — see PROOF.md §6.
- `softmax_check.rt` + `run.sh` — property harness on the real
  Rattle core f32 exp with a replica of the engine softmax.
  `./run.sh` (needs pinned compiler checkout; `RATTLE_ROOT` to
  override). Output in `run.txt`.
- `test_softmax_props.py` — independent libm-`expf` mirror tests:
  `python3 -I proof-softmax/test_softmax_props.py`.
- `harness.py` — s318 stdlib-only fast subset (1054 cases) + engine
  source needles, wired into CI python job. Tested, not proved;
  full numpy suite above stays the local run.
