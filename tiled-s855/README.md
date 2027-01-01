# s855 orig-layout tiled unpack vs repack lane16 (price spike)

s744 context: ggml tiled matmul is in-tree/default-on, batch>=8,
Q2-6_K+IQ, ORIG packed layout (`extra==NULL`), 256x256 window,
512KB/thread workspace; repack and tiled are mutually exclusive
per tensor — ggml pays either repack RSS or per-call tile unpack,
never both. Rat shipped (`engine-v20-residue`) always pays the
repack: TU bytes 648,509,440 for 0.6B (s710), auto HWM ~716MB,
vs GGUF file 379MB. This spike prices the ggml arm for rat:
per (16-row group x 256-block) unpack packed Q4_K/Q6_K orig
blocks into a bounded lane-layout tile (w 4KB + sc/mn/d lane
vectors, <8KB total), reuse tile across all 8 token-blocks of
T=128, same integer S/M + epilogue association as shipped
lane16 => bitwise exact by construction. No persistent repack;
orig stays packed (mmap file-backed in an engine integration).
Spike only: no engine/KV/qwen4/proved/Quill surface touched,
no promotion, $0.

Bench: one 0.6B layer matmat set (Q4 2048x1024, 1024x1024 x2,
1024x2048, 3072x1024 x2; Q6 1024x3072), T=128, synthetic
deterministic packed blocks + Q8K acts/bsums, shipped TU
`vnni_prefill_matmat_bs` (repack arm) vs tiled arm, paired
interleaved ABBA [VM EPYC-9D25 t1] taskset cpu3, bench flock.
RSS: exact persistent bytes per arm (repack `vnni_prefill_bytes`
sum vs packed orig bytes + workspace) + fresh-process HWM delta
per arm for one layer set; model-scale = x28 layers + known
s710 TU total / file size (no 28-set alloc: MemAvailable tight).

## Hypotheses (before any build/run, rule 12)

Gate (row): keep if paired pp ratio tiled/repack >= 1.02 OR
RSS win; else kill-record. RSS win pre-defined: persistent
bytes tiled <= 0.65x repack AND workspace <= 512KB/thread
(ggml bound) AND exact.

- H1 exact [VM t1]: tiled output bitwise == repack output,
  all 7 shapes Q4+Q6, T=128. Why: identical S/M integer sums
  and epilogue association/order per output element; only
  weight operand source differs (tile vs persistent repack).
- H2 pp [VM t1]: paired pp ratio tiled/repack **0.70-0.97**
  (tiled slower; speed gate >=1.02 expected FAIL). Why: unpack
  adds ~1 scalar/vector op per weight element per matmat call
  (15.7M elems/layer-set) on top of identical dpbusd count;
  repack amortises unpack over every call. Partial offset:
  packed orig streams 0.56/0.82 B/elem vs repack 1 B/elem,
  tile L1-hot across token-blocks. If ratio >=1.02, H2 fails
  happily and tiled is a default candidate, not just low-RAM.
- H3 RSS: persistent tiled/repack **0.55-0.65** per layer set
  (packed 144/210B per 256 vs repack 256B + meta); workspace
  <8KB. Model scale: ~379MB file-backed (reclaimable) vs
  648.5MB anon TU; anon win >> HWM win. RSS gate expected PASS
  => verdict keep-as-low-RAM-mode, not default, if H2 fails.
- H4 load: loadavg may exceed 2 (parallel lanes); paired ABBA
  median only, absolutes unquotable; A/A (repack vs repack
  halves) within 0.97-1.03 or ratio magnitude inconclusive.
