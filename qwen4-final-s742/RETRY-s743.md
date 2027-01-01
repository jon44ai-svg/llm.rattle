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
