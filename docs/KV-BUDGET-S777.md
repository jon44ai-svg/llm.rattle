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
