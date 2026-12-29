# s695 fair6 harness parity — summary [VM t1]

Run 2026-12-29 17:04–17:11 UTC, Jon-declared quiet window.
Loadavg1 0.78 before / 1.21 after; cpu3 2% busy pre-run.
Result: `harness-result-s695.json` (bench-result/1).
Host: AMD EPYC 7D13 (Phase 2 sessions: EPYC 9D64).

| shape | target | median tok/s [VM t1] | paired ratio vs C_ggml |
|---|---|---:|---:|
| pp128-pp | A_kvauto | 59.03 | 0.6355x |
| pp128-pp | B_v19 | 56.76 | 0.6279x |
| pp128-pp | C_ggml | 92.95 | — |
| pp128-pp | C_ggml__aa | 93.08 | 1.0020x |
| pp128-tg | A_kvauto | 23.86 | 0.7716x |
| pp128-tg | B_v19 | 24.35 | 0.7915x |
| pp128-tg | C_ggml | 30.65 | — |
| pp128-tg | C_ggml__aa | 30.74 | 1.0039x |

A/B paired medians [VM t1]: pp 1.0400, tg 0.9906.
Identity: gen_sha `6f9867799d6f` every A/B run, Paris clean.

Verdict vs pre-registered bands: identity held, A/A held,
tg parity held; **pp parity FAILED** (A/B 1.0400 vs
0.9952±0.03; A/C 0.6355 vs 0.5382±0.05). Not inconclusive:
A/A tight in a quiet session. Likely cause: VM host CPU
changed (EPYC 7D13 now vs 9D64 in Phase 2) under the same
[VM t1] label; ggml pp fell disproportionately vs original
fair6 absolutes. No thresholds tuned. Numbers are harness
parity evidence only, not a speed claim, and do not
transfer to Jon's PC or phone.
