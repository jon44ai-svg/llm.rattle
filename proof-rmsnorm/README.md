# proof-rmsnorm — s705 proof (s42+s175) + s330 harness

- `PROOF.md` — paper proof of the RMSNorm contract (error bound
  gamma_n/2+6u, zero/sign exact, |y_i| <= sqrt(n)|w_i|), extremes,
  obligation-3 discharge by shipped `guard_finite(ss)` at all five
  `engine-v20-residue` norm sites, draft-contract counterexample
  (x*w overflow) and the requires it forces, machine-check
  blockers. Re-derived 2026-12-29: s175 jewel worktree unreachable.
  **Paper-proved + tested, not machine-checked.**
- `harness.py` — stdlib-only, CI python job: shipped-engine needles
  (5/5 ss guards), finite-grid properties, error bound vs f64
  exact, counterexample, unguarded-replica extremes. PASS
  cases=888 worst_bound_fraction=0.3788 at s705.
- `S705.md` — hypotheses first + checked (rule 12).
