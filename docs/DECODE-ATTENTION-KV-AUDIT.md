# Decode / attention / KV audit (s371–s373, 2026-12-27)

No new bench. All numbers cited are prior labelled results [VM t1]
unless stated; shipped engine remains `engine-v17`, nothing promoted.

## s371 decode kernel audit
- Baseline decode 75.1% of ggml [VM t1] (archive/bench-fair5); kernel-bound,
  not DRAM-bound (s118: triad 38.10 GB/s [VM t1], ceiling ~97 tok/s).
- Settled win in candidate: top-k threshold-select, seeded-identical,
  paired temp decode 1.742–1.807× (s321/s352 [VM t1]); s365 rerun
  1.285–1.501× under severe contention does not supersede magnitude.
- Quiet greedy: kvauto dec 1.040 [1.008,1.076] (s332 [VM t1]);
  combine/optstrict 1.033 ranges straddled 1.0 (s272/s296).
- Biggest priced lever not integrated: foreign VNNI decode
  c_matvec 0.694/0.690, ~1.45× matvec, exact (s329 [VM t1]),
  1.417× layout; gated on Jon foreign-C trust (s305/s337), do not
  bundle with promotion. In-process VNNI N=1 0.606/0.614 (s302)
  shows ABI/layout cost ~13%.
- Closed/null: slim Q6 (s198), prefetch (s130), fused SwiGLU
  0.65–0.79× (s147), hugepage stream 1.003 null (s304),
  prompt-lookup speculation NO-GO, re-gated c≈2.94 α≈0.73 (s339).
- Next ungated: prefill matmat first (52.8% ggml), then VNNI trust.

## s372 attention audit
- KV-f16 quality passes: real-KV cos_min 0.99999, KL ~7e-6 (s203);
  ppl no measurable degradation, 8 texts/2605 tokens (s204).
- Per-row KV Q8 decisively failed real-KV replay (cos_min down to
  -0.04, outlier channels amax p99 ~230); do not integrate.
- kchan128 passes quality, 59,136 B/token vs f16 114,688, but
  0.87× ctx1024 / 0.92× ctx4096 vs f16 [VM t1 contended] (s216):
  bytes-only, ctx≥16k fallback gated on ctx32k bench.
- Short-context f16 speed cost real: dec 0.954–0.960 quiet
  (s296/s332 [VM t1]); f16 default-on unsupported.
- Long-context speed still owed: four memory-blocked honest
  no-runs (s336 MemAvailable 0.27–0.48 GiB <1.59 GiB need);
  schedule idle VM/Colab, not parallel waves. RSS exact:
  −229 MB ctx2048, −459 MB ctx4096.

## s373 KV audit final
- Candidate stack: combine-strict → optstrict-kvguard →
  shapepolicy → kvauto (`engine-v19-kvauto/`), default f32
  bit-identical gen_sha 6f9867799d6f, f16 4a9dee8c4031.
- `--kv auto` T=4096 opt-in only, exact boundary cap4095→f32,
  cap4096/4097→f16 tiny probe (s314); real above-T identity
  follows boundary+f16 pin, no real above-T run (memory).
- kv16_load inf/NaN fixed exhaustive 65,536 patterns (s277);
  QA 28/30 identical incl. explicit `--kv auto` (s365), ppl
  byte-identical f32/f16/auto (s351).
- Decision owed: B+ kvauto if Jon accepts opt-in auto T=4096,
  else B optstrict; promotion execution runbook s335.
