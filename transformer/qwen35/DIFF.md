# Qwen3.5 vs Qwen3: architecture diff (s105)

Source: llama.cpp `ggml-org/llama.cpp` at commit a7309679 (2026-12-27):
`src/models/qwen35.cpp`, `src/models/qwen3.cpp`, `src/llama-model.cpp`,
`conversion/qwen.py` (`Qwen3_5TextModel`, `Qwen3NextModel`). Nothing here was
read from a real Qwen3.5 GGUF: this machine can't reach Hugging Face, so every
item is "as llama.cpp loads it" and the first real file must be checked
against `arch_check.py`.

**Bottom line:** Qwen3.5 is not a Qwen3 with new sizes. It is a hybrid: 3 of
every 4 layers are gated-delta-net linear attention with a recurrent state, and
only every 4th layer is full attention. Our engine can reuse the Q4_K/Q6_K
matvec, RMSNorm, SwiGLU FFN, embedding and logits; it needs new kernels for the
linear-attention layers, a different RoPE, an output gate on attention and a
state cache beside the KV cache.

| area | Qwen3 (`qwen3`) | Qwen3.5 (`qwen35`) | engine impact |
|---|---|---|---|
| GGUF arch | `qwen3` | `qwen35` (MoE variant `qwen35moe`) | loader must dispatch on `general.architecture` |
| layer kinds | all full attention | linear unless `(i+1) % full_attention_interval == 0` (default 4), or the explicit `qwen35.attention.recurrent_layers` array | new layer type; per-layer flag from metadata |
| sizes in llama.cpp | 28 layers (0.6B/1.7B) | 24 layers (0.8B at n_embd 1024, 2B), 32 (4B at 2560, 9B) | still metadata-driven, no new constants |
| pre-attn norm | `attn_norm`, RMS | `attn_norm`, RMS | same kernel |
| pre-FFN norm | `ffn_norm` | named `attn_post_norm`, used exactly where Qwen3 uses `ffn_norm` (residual taken before it) | tensor name mapping only |
| norm weights | stored as is | converter stores `w + 1` for every `*norm.weight` except `linear_attn.norm` | none at runtime: GGUF already holds `1 + w`; a loader must NOT add 1 again |
| full-attn Q proj | `attn_q` `[H, nq*D]` | Q proj is `nq*D*2`: query plus a per-head gate | split the output; `attn = attn * sigmoid(gate)` before `attn_output` |
| QK-norm | per head, before RoPE | same, on full-attn layers | same kernel |
| RoPE | NeoX rotate-half over full head_dim, theta from metadata | interleaved M-RoPE (`LLAMA_ROPE_TYPE_IMROPE`), `rope.dimension_sections` required (default `[11,11,10,0]`), rotated dims = head_dim x `partial_rotary_factor` (0.25 by default) | new rope kernel; text-only use puts the same position in all sections, but rotated pair layout and partial dims differ from Qwen3 |
| attention scale | 1/sqrt(D) | 1/sqrt(D) unless `attention.scale` is set | read the key |
| linear-attn tensors | none | `attn_qkv` (or fused `attn_qkv_gate`), `attn_gate` (z), `ssm_conv1d`, `ssm_dt.bias`, `ssm_a` (stored as `-exp(A_log)`), `ssm_beta`/`ssm_alpha` (or fused `ssm_beta_alpha_cat`), `ssm_norm`, `ssm_out` | all new |
| linear-attn math | — | causal conv1d (kernel `ssm.conv_kernel`) + SiLU on q,k,v; beta = sigmoid(b); g = softplus(a + dt_bias) * ssm_a; gated delta rule over a per-head state `[d_state x d_state]`; output RMS-normed by `ssm_norm` then multiplied by SiLU(z); `ssm_out` back to H | new kernels: conv1d step, delta-rule state update, gated norm |
| per-token cache | KV per layer | KV only on full-attn layers; conv window + recurrent state on linear layers (fixed size, does not grow with context) | new state buffer; KV memory drops about 4x |
| metadata keys new | — | `ssm.conv_kernel`, `ssm.inner_size`, `ssm.state_size`, `ssm.time_step_rank` (= v heads), `ssm.group_count` (= k heads), `full_attention_interval`, `rope.dimension_sections` | loader getters |
| MTP head | none | optional NextN block after the main layers (`nextn.*` tensors), not run in the main pass | ignore for greedy decode; relevant to s170 |
| tied embeddings | yes for 0.6B/1.7B | `output.weight` optional, falls back to `token_embd` | `lm_head_tensor` (kernels/ref/matvec.py) already handles both |

Out of scope for s105, listed for s106/s107: chat template and tokenizer
(s107), MoE routing (`qwen35moe`, s112-s113).

Gate: `python3 -I transformer/qwen35/test_arch_check.py` — the layer-pattern
rule and the tensor/key lists above are encoded in `arch_check.py` and checked
against synthetic GGUFs for both arches written with llama.cpp's gguf-py.
