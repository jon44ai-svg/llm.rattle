# proof-rmsnorm — s330 harness (s175 findings)

`harness.py` — stdlib-only fast subset + engine-v17 source needles,
wired into CI python job. **Tested, not proved.** The s175 RMSNorm
proof is authored in its own worktree, not merged or verified;
this harness pins the behaviour quoted in
`docs/PRODUCER-OBLIGATIONS.md` obligation 3 so it cannot drift
silently: finite-grid bound |y_i| <= sqrt(n)|w_i|, sign, zero,
scale invariance; extremes — ss overflow (RMS >~ 5.7e17 at
n=1024) silently zeroes the norm, NaN poisons all outputs,
inf gives NaN at its lane and 0 elsewhere, denormals safe.
Discharge stays the P0 `ss` finite assert / residual invariant;
nothing here machine-checks the norm.
