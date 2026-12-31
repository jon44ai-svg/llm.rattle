# Qwen4 final pod — run 53055307587 (2027-01-01) FAILED pre-sequence

Workflow: runpod-final on main `e444508`, defaults cpu3g-16 /
EU-RO-1 / max 68 min / refuse hourly >$0.70. Jon hard cap $1.00,
one pod, no retry.

- Pod `gzqm2sbhbktigm` (rattle-final-53055307587-1) created
  2026-12-31T23:26:47Z, RUNNING, $0.64/hr (pod.json here).
- Every exec returned 409 "Pod container is starting, retry
  shortly". `wait --timeout-s 600` exited 1 after ~127 s:
  `pod_exec` capped busy retries at 12 attempts regardless of the
  wait budget. Fetch retried 409 another ~2 min, no results.json.
- Pre-registered sequence never started: no download/build, no
  Paris sanity, no MMLU-Pro, no paired bench. No numbers claimed;
  host CPU label unknown (exec never ran).
- Delete: DELETE -> 204, confirmed gone (404) 23:31:02Z; cleanup
  job found no pod by exact name. Terminate-don't-stop held.
- Lifetime ~4.3 min, ~$0.045 estimated excl. disk, of $1.00 cap.
- Fix: `pod_exec(busy_deadline_s=...)`, `cmd_wait` passes its
  remaining timeout. No second pod without Jon's authorization.

Run: https://github.com/jon44ai-svg/llm.rattle/actions/runs/53055307587
Artifact: runpod-final-53055307587-1 (pod.json only, 580 B).
