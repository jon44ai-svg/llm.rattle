# engine-v19-kvauto-decode2 (s413/s414 candidate, 2026-12-28)

Shipped `engine-v19-kvauto` + Q4 slice-hoist/u8 + Q6
slice-hoist/k-unroll4. Kernel-only, same layouts/converters,
per-accumulator order unchanged. Hypotheses + results:
`perf-decode-lean51/README.md`. Not shipped; promotion is
Jon's call after a quiet paired bench.
