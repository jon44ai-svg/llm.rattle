# s743 Qwen4 final pod retry (Jewel, 2027-01-01 night)

Quill's fresh final pod (run 53057834595, s738/s742) failed in
build_candidate: `git fetch origin 01736db1...` against
openrattleorg/rattle prompts for a GitHub username (fetch-by-SHA not
served unauthenticated; reproduced locally 2027-01-01 with
GIT_TERMINAL_PROMPT=0, rc=128). Pod deleted, est ~$0.045. Board said
no retry without Jon; Jon 01:56 IST approved one additional $1.00
Jewel run — this retry is that run. No further retry without Jon.

Fix: pod_paris.py + pod_bench.py fetch the pinned Open Rattle tree as
a codeload tarball (sha256 7cba1e9e... measured 2027-01-01, top dir
rattle-01736db1...), extract strip-components=1, pin marker file.
Dry-verified locally via the exact build_candidate() path before
dispatch (result in PR / RUN.md). runpod-final.yml gains RunPod
clientBalance preflight+postflight print steps (GraphQL myself, no
spend; postflight may lag billing).

## Hypotheses
Unchanged from docs/qwen4-tier-c-waves.md H-C4 + final pod
pre-registration (reused, not edited after results). Infra
hypothesis added: build_candidate completes on-pod (tarball fetch
unauthenticated, sha matches) and the sequence reaches bench+MMLU
within the 68-min cap; hourly refuse >$0.70, wrap $0.80, hard
terminate, deletion confirmed 404. Spend: this pod <=$0.95 of Jon's
additional $1.00; balance pre/post printed in step summary.

## Hypotheses checked
Filled after the run: predicted vs measured per H-C4, balance
pre/post, actual pod lifetime/cost estimate, deletion verified.

Run 53059718067 (main 025a62d) SUCCESS, pod deleted+cleanup success.
[runpod-cpu3g-16, EPYC 9655P, EU-RO-1, $0.64/hr, lifetime ~30.2 min,
est ~$0.32 excl disk; sequence elapsed 1774s]
- build_candidate ok 28.0s (tarball fix held on-pod); Paris exact.
- MMLU-Pro paired n=50: candidate 0.54 (27/50) vs ggml 0.56 (28/50),
  diff -0.02, McNemar p=1.0, letter agreement 0.56, KL cand||ggml 1.04.
  Not comparable to published MMLU-Pro (subset, letter scoring).
- Paired bench t8: pp128 cand 11.012 vs ggml 41.273 tok/s ratio 0.267;
  tg32 cand 7.134 vs ggml 20.440 ratio 0.349. t1 pp ratio 0.193.
  Speed gap remains large; accuracy near parity on this subset.
- Balance pre/post print FAILED 401 (Bearer auth wrong for RunPod
  GraphQL); fixed to api_key query param + runpod-balance.yml
  no-spend workflow to verify/read balance. Actual balance still
  unknown until that runs; spend estimate above from pod lifetime.
Hypotheses checked: infra hypothesis HELD (build+bench+MMLU inside
cap). H-C4 speed/accuracy: accuracy parity-ish held on n=50 subset;
speed vs ggml still ~0.27-0.35x at t8 — next levers are kernel/
threading rows from refill, not another final pod.
