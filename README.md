# llm.rattle

Verified Rattle LLM engine: Qwen-class inference with proved AVX2
quantized kernels (`asm fn`), built overnight 2026-12-26/27.

## Layout
- `crates/q4k-asm/` — Stage A proved `vpmaddubsw` dot kernel + bench harness
  (synced with Open Rattle checkout `examples/q4k-asm` for Colab builds)
- `kernels/q6k/` — Q6_K kernel design + exact integer reference
- `loader/` — GGUF loader design/impl
- `tokenizer/` — BPE tokenizer design + toy reference
- `transformer/` — Qwen3 wiring design
- `qa-bench/` — QA gate questions + kernel/model bench harness
- `docs/OVERNIGHT-2026-12-26.md` — timestamped overnight log

## Status
Tier-0 gate: q4k-asm proved build on Colab (warm Bazel cache).
Full model inference is the larger goal; see transformer DESIGN.md
for the S0-S4 slice plan. No weakened contracts, axioms, or holes.
