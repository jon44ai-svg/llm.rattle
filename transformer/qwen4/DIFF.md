# Qwen4 (llama.cpp `qwen4exp`) vs Qwen3.5: architecture diff (s112)

Source: llama.cpp at commit a7309679 (2026-12-27): `src/models/qwen4exp.cpp`,
`conversion/qwen4exp.py`, `src/llama-arch.cpp`. No real file was read (this
machine can't reach Hugging Face).

**Naming:** llama.cpp has one architecture, `qwen4exp`, for the HF classes
`Qwen4ExpFor*`, `Qwen4MoeFor*` and `Qwen4For*`. Its converter's example
checkpoint is `Qwen/Qwen3.8-Flash-Next`, and its docstring calls the model
"Qwen3.8-Flash-Next". So in llama.cpp today **Qwen3.8 and Qwen4 are the same
architecture**; there is no separate `qwen38`. This is relevant to s109/s110
too. Sizes llama.cpp knows: 40 layers = 35B-A3B, 48 layers = "A3B".

**Bottom line:** everything Qwen3.5 needs (DIFF in `../qwen35/DIFF.md`) plus four
new pieces: MoE FFN with a gated shared expert, hyper-connections in place of
layer norms, sparse (indexer top-k) attention on full-attention layers, and
per-layer n-gram hash embeddings (PLE) on one linear layer.

| area | Qwen3.5 (`qwen35`) | Qwen4 (`qwen4exp`) | engine impact |
|---|---|---|---|
| layer pattern | linear unless `(i+1) % full_attention_interval == 0` | same rule; interval must be non-zero | reuse `layer_kinds` |
| linear attention | gated delta net | same (shared code path) | reuse s106 work |
| FFN | dense SwiGLU | MoE when `expert_count > 0`: router `ffn_gate_inp` `[H, E]`, **softmax** gating, top `expert_used_count`, weights renormalised, times `expert_weights_scale`; experts `ffn_{gate,up,down}_exps` (or fused `ffn_gate_up_exps`); plus a shared expert `ffn_{gate,up,down}_shexp` scaled by `sigmoid(ffn_gate_inp_shexp · x)` (one scalar per token) | new: router matvec + top-k select (s113), expert matvec over 3-D tensors (`MUL_MAT_ID`), shared-expert gate |
| expert width | — | per-layer `expert_feed_forward_length` array or scalar; shared `expert_shared_feed_forward_length`, default `n_ff` | metadata getters |
| residual stream | one H-wide stream, RMSNorm before attn/FFN | `hyper_connection.count` (must be > 1) parallel streams; `hc_attn_norm`/`hc_ffn_norm` `[H, hc]` and low-rank `hc_*_down/up` mix streams in place of every layer norm; `hc_head_*` merges them before the LM head | new mixing kernel; residual memory x `hc` |
| full attention | dense causal over all past tokens, sigmoid output gate | adds an indexer (`indexer.q_proj`, `indexer.k_proj`, their norms; `attention.indexer.head_count`, `key_length`, `top_k`) that picks the top-k past positions per query; optional `attention.compress_ratios` per layer | new top-k selection and gathered attention; KV read becomes sparse |
| embeddings | token embedding only | plus PLE: `per_layer_token_embd` n-gram hash embeddings (`ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`) on one layer, which must be a linear layer | new lookup + small conv; state lives in the recurrent cache |
| RoPE | interleaved partial M-RoPE | same (`_Qwen35MRopeMixin`) | reuse |
| MTP | optional NextN block | optional NextN block with its own `hc_head_*` | s170 |

Gate: `python3 -I transformer/qwen35/test_arch_check.py` now also builds a
synthetic `qwen4exp` GGUF and checks layer kinds, MoE tensors and the new keys.
