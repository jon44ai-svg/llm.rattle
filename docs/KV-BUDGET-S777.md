# KV bytes/token budget at 4k/8k/32k: f32 vs f16 vs q8_0 (s777)

Accounting only — no engine change. Inputs are the s785 roofline
(`docs/ROOFLINE-S785.md`, `tools/roofline.py`): Qwen3-0.6B Q4_K_M
weights 390,753,280 B/token, 28 layers x 8 kv-heads x 128 head_dim,
measured read BW 22.0 GB/s [VM EPYC-9D25 t1]. Decode reads the whole
KV cache per token, so KV bytes/token = ctx x per-ctx-token bytes,
and tok/s <= BW / (weights + KV) is a ceiling, not a prediction.

Exactness/KL: f32 is the shipped default; f16 KV is the shipped
opt-in (`--kv f16`, s149 numerics, KV-AUTO-THRESHOLD.md); q8_0 KV
does not exist in the engine — it is lossy and would need its own
KL/exactness gate before any keep claim (s777 row gate: paired
decode [VM host t1] ctx-labelled, keep only >=1.02x). This doc
budgets the bandwidth prize; it does not claim the speed.

## Hypotheses (pre-registered 2027-01-01, before the budget run)

- H1: KV per ctx token is exactly 229,376 B (f32) / 114,688 B (f16)
  / 60,928 B (q8_0 = 57,344 elems x 34 B/32-elem block = 1.0625
  B/val, -46.9% vs f16, -73.4% vs f32). Why: pure block arithmetic
  on the s785 config; head_dim 128 is a multiple of the 32 block.
- H2: KV share of bytes/token at ctx4096 is >=65% (f32), ~55%
  (f16), ~39% (q8); at ctx32768 even q8 KV is >=80% of
  bytes/token. Why: KV grows linearly in ctx, weights are fixed
  at 0.391 GB; s785 already measured 70.6% f32 at ctx4096.
- H3: Roof tok/s at 22.0 GB/s [VM EPYC-9D25 t1] falls below
  17 tok/s by ctx4096 on f32 and below 3 tok/s at ctx32768;
  q8 lifts the ceiling >=2x vs f32 at ctx4096 and >=3x at
  ctx32768, and >=1.3x vs f16 at ctx4096. Why: ceiling ratio =
  inverse bytes/token ratio, and KV dominates the denominator.
- H4: Resident KV footprint at ctx32768 exceeds the weights by
  >=5x on f32 (~7.5 GB) and still >=5x on q8 relative to its own
  per-token read — i.e. capacity, not just bandwidth, fences
  32k on small machines regardless of KV dtype. Why: footprint
  = the same ctx x per-ctx-token product.
- H5: The budget will show f16 (already shipped) captures most
  of the *available-now* win at 4k, while q8's extra prize only
  becomes decisive (>=1.5x ceiling vs f16) at ctx>=8192 — so a
  q8-KV engine row is justified by long ctx, not by 4k. Why:
  weights dilute KV savings at short ctx.

## Budget (exact arithmetic, `tools/roofline.py --kv f32|f16|q8`)

Per ctx token: f32 229,376 B, f16 114,688 B, q8_0 60,928 B.
Weights fixed 390,753,280 B/token. Roof at the s785 measured
22.0 GB/s [VM EPYC-9D25 t1] — ceiling only; real decode also pays
attention compute and, for q8, dequant, and sits at 9.6–13.3 GB/s
effective on measured hosts (s785), so realised tok/s will be
below every roof number here. Ratios are bytes/token ratios:
they hold on any machine where decode is BW-bound, and shrink
toward 1 where it is not.

| ctx | KV dtype | KV read/token = resident KV | bytes/token total | KV share | roof tok/s @22 GB/s | ceiling vs f32 | ceiling vs f16 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4096 | f32 | 939.5 MB | 1,330.3 MB | 70.6% | 16.54 | 1.000x | — |
| 4096 | f16 | 469.8 MB | 860.5 MB | 54.6% | 25.57 | 1.546x | 1.000x |
| 4096 | q8_0 | 249.6 MB | 640.3 MB | 39.0% | 34.36 | 2.078x | 1.344x |
| 8192 | f32 | 1,879.0 MB | 2,269.8 MB | 82.8% | 9.69 | 1.000x | — |
| 8192 | f16 | 939.5 MB | 1,330.3 MB | 70.6% | 16.54 | 1.706x | 1.000x |
| 8192 | q8_0 | 499.1 MB | 889.9 MB | 56.1% | 24.72 | 2.551x | 1.495x |
| 32768 | f32 | 7,516.2 MB | 7,906.9 MB | 95.1% | 2.78 | 1.000x | — |
| 32768 | f16 | 3,758.1 MB | 4,148.8 MB | 90.6% | 5.30 | 1.906x | 1.000x |
| 32768 | q8_0 | 1,996.5 MB | 2,387.2 MB | 83.6% | 9.22 | 3.312x | 1.738x |

Bandwidth saved per decode token vs f32: f16 saves 469.8 MB
(ctx4096) / 939.5 MB (8192) / 3,758.1 MB (32768); q8_0 saves
690.0 / 1,379.9 / 5,519.7 MB. Note the symmetry: f16 at ctx8192
moves exactly the bytes f32 moves at ctx4096 — each KV halving
buys one ctx doubling at fixed roof tok/s, until weights matter.

Reading: at ctx>=4096 decode is a KV-bytes problem first (s785
H5, extended). Shipped f16 KV already raises the ceiling
1.55–1.91x over f32 across 4k–32k; q8_0 would add a further
1.34x (4k) / 1.49x (8k) / 1.74x (32k) of ceiling — before dequant
cost and KL. That is the prize a q8-KV engine row must defend
against its >=1.02x paired-decode gate; even capturing a third
of the 8k ceiling gap clears it, if attention stays BW-bound.
Capacity: resident KV at 32k is 7.52 GB (f32) / 3.76 GB (f16) /
2.00 GB (q8) against 0.39 GB of weights — 32k needs q8 or f16
on memory-constrained hosts regardless of speed.

Reproduce: `tools/roofline.py MODEL.gguf --kv q8 --ctx
4096,8192,32768 --bw-gbs 22.0` (BW label is the caller's:
22.0 GB/s is [VM EPYC-9D25 t1] from s785, not portable).
Tests: `python3 tools/test_roofline.py` (3 passed; s750
`tools/test_decode_bw_report.py` still 4/4).

## Hypotheses checked

- H1 HELD exactly: 229,376 / 114,688 / 60,928 B per ctx token.
- H2 HELD: KV share 70.6/54.6/39.0% at ctx4096 (f32/f16/q8);
  q8 still 83.6% at ctx32768.
- H3 HELD: f32 roof 16.54 tok/s @ctx4096, 2.78 @ctx32768
  [VM EPYC-9D25 t1, 22.0 GB/s]; q8 ceiling 2.078x f32 @4k,
  3.312x @32k, 1.344x f16 @4k.
- H4 HELD: resident KV @32k = 7.52 GB f32 (19.2x weights),
  2.00 GB q8 (5.1x weights).
- H5 PARTLY FAILED: f16 does capture most of the available-now
  win at 4k, but q8-vs-f16 ceiling is 1.495x at ctx8192, just
  under the predicted >=1.5x — the >=1.5x line is crossed
  between 8k and 32k (1.738x), not at 8k. A q8-KV row is
  justified at ctx>=8192 anyway (1.49x ceiling is not marginal),
  but the honest threshold statement is ~9k, not 8k.
