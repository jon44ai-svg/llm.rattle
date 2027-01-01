# s863 — 4K T0 software prefetch in matvec512 (from s753)

Jo approved $0. Shipped `engine-v20-residue`, foreign-C TU only,
UNPROVED; no Quill/KV/Qwen4/proved change. Env flag
`RATTLE_PREFETCH=1`, default off. Scope: zmm decode kernels
`matvec512_q8k` (incl. argmax, the shipped decode path) and
`matvec512`; ymm/R4 untouched. Prefetch: `_MM_HINT_T0` at
weight pointer +4096B (one [block][gc] panel = 64 gc x 64B)
per dpbusd load, bounds-checked against the weight allocation.

## Hypotheses (before any run)

- H1 identity [VM t1]: exact — prefetch is architecturally
  side-effect-free (no fault, no value change), so gen_sha
  `6f9867799d6f` pp128/gen128 and Paris hold with flag on and
  off; flag off is the shipped kernel plus one cached-flag
  branch per chunk.
- H2 decode speed [VM t1]: paired interleaved AB/BA decode
  ratio flag-on/flag-off median **0.99–1.01x**, i.e. below the
  1.02 keep gate. Why: DEAD #5 (s130) — no prefetch distance
  won; the repacked weight stream is fully sequential
  (g16>b>gc contiguous), so the HW prefetcher already tracks
  it, and +4K T0 adds one instr per 64B dpbusd load plus L1
  pollution pressure. s753's ggml patch context (Q4_K vec_dot
  over ggml's non-repacked layout, L2 distance tuning) does
  not transfer to our sequential repack. Keep only if paired
  median >=1.02; else kill (flag stays default-off dead code
  or is removed per verdict — record, don't promote).
- H3 prefill [VM t1]: unchanged within noise (prefill TU
  untouched; pp128 ratio ~1.00). Any pp move = contention.
- Load: loadavg ~2 at start; paired ratios only, absolutes
  unquotable; bench flock serializes.

## Hypotheses checked

- H1 held: gen_sha `6f9867799d6f` every run (18/18) and Paris
  both arms [VM t1]; `prefetcht0` present in binary (16 sites).
- H2 gate FAILED => KILL: paired decode median **0.9617x**
  (range 0.5075–1.5676, 9 AB/BA rounds) < 1.02 keep gate.
  Magnitude inconclusive: loadavg 4.1→2.0, pp absolutes swung
  49–119 tok/s (steal regimes); fast-regime rounds 4–6 printed
  1.026–1.068, so a quiet rerun is the reopen condition, not
  a keep. DEAD #5 stands.
- H3 inconclusive: pp paired median 1.0465x despite prefill
  untouched — contention drift exceeds the gate width; absolutes
  unquotable.
- Verdict: integration reverted from shipped TU; patch kept as
  `integration.patch`, evidence `paired.py`/`paired.log`.
  No promotion, flag does not ship.
