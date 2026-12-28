# engine-v19-kvauto-decode2 (s413/s414, shipped s660 2026-12-28)

Previous shipped `engine-v19-kvauto` + Q4 slice-hoist/u8 + Q6
slice-hoist/k-unroll4. Kernel-only, same layouts/converters,
per-accumulator order unchanged. Hypotheses + results:
`perf-decode-lean51/README.md`. **Shipped 2026-12-28 08:06 IST
(s660, Jon's decision)** after quiet paired bench s457:
decode 1.0639x / pp 0.9825x vs kvauto [VM t1], gen_sha
identical. Flags unchanged (`--kv f32|f16|auto`, default f32,
auto T=4096). Rollback: `engine-v19-kvauto/`.
