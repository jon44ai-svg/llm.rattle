# Qwen4 tier C8 (s851): quant matrix + qwen35 generality — local legs

Plan: `docs/qwen4-tier-c5-c10-plan.md` C8. This dir is the
non-download, non-pod part only: IQ/small-quant dequant+matvec
synthetic vs a ggml oracle, requant KL-gated probe synthetic,
qwen35 metadata/loader validator synthetic fixture, and manifest
proposals for Jon's per-model approval. NO HF download and NO pod
spend in this row without Jon's specific manifest approval + cap.
Shipped engine untouched; candidate `engine-qwen4/` dispatch is
extended only where a synthetic gate covers it.

Candidate dispatch today (`engine-qwen4/engine_qwen4.rt`):
F32/BF16/Q8_0/Q4_K/IQ4_NL dispatched; IQ4_XS/IQ1_S/IQ1_M/IQ2_*/IQ3_*
parse and reject by name. C8 quant matrix (plan): Q8_0 (already
dispatched), IQ4_XS-class, UD-IQ1_S-class. PLE table is a constant
11.52 GB shard in every unsloth UD quant (metadata, see manifests),
so small-quant totals floor at ~21.9 GB, not ~9.8 GB resident as
the plan estimated — resident/shelf split is a pod/Jon leg.

## Hypotheses

- H1: Python dequant for IQ4_XS/IQ1_S/IQ1_M/IQ2_XXS/IQ3_XXS
  (types a UD-IQ1_S/IQ4_XS file can carry) matches ggml
  `dequantize_row_*` bitwise (f32) on seeded random blocks, and
  scalar matvec over dequantised rows matches an f64 oracle to
  f32 accumulation error. Grid tables are ggml constants (MIT),
  extracted, not re-derived.
- H2: IQ4_XS needs no grid table (kvalues_iq4nl already in the
  candidate), so it can join candidate dispatch as a scalar exact
  path; IQ1_S-class needs the 2048-entry iq1s grid in Rattle —
  priced, not landed here if it bloats the candidate unproved.
- H3: requant/ternary probe (synthetic MoE-expert-like weights,
  KL vs BF16-class reference logits): ternary/2-bit requant of
  expert matrices fails the pre-registered gate (mean KL <= 0.07,
  top-1 flips <= 3%) like dense 1.7B did (KL 0.141), unless
  per-row scale calibration rescues it. Kill fast if so.
- H4: qwen35 validator accepts a synthetic qwen35 GGUF header
  (18 linear + 6 full at 0.8B scale, ssm_* keys) and rejects by
  name: wrong arch, missing ssm keys, nextn/MTP, undispatched
  tensor types (e.g. Q6_K output at 27B scale). No real file.
- H5: manifest proposals are completable from HF metadata APIs
  alone (repo, pinned revision, exact files, size, lfs sha256)
  for UD-IQ1_S, UD-IQ4_XS, Q8_0, Qwen3.5-0.8B Q8_0; tensor-type
  inventory inside those files is NOT knowable from metadata and
  stays an explicit unknown until Jon approves a download.

## Hypotheses checked

(Filled after the runs; never edit Hypotheses above.)
