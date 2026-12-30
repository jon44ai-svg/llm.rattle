# s726 — Qwen4 (qwen4exp) Rattle trunk candidate, synthetic scale

Jon authorised Qwen4 MoE implementation 2026-12-31 (wave 1). This is
the Rattle candidate trunk: full qwen4exp forward semantics at
**synthetic scale only — NOT real-35B support, no speed claim**.
VM shard download stays paused; real-35B Paris remains gated on Jon
resuming the download or choosing remote RAM. No downloads, no spend
in this lane. Shipped `engine-v20-residue` untouched.

Semantics sources (read, not guessed): llama.cpp
`src/models/qwen4exp.cpp` (HC mix/combine, PLE, QSA indexer, full
attn, linear attn, MoE+shared), `delta-net-base` (gated delta net),
`archive/qwen4-synth-s115/model.py` (475-line f64 reference,
default_config hidden=64 hc=4 layers=4 LLLF, PLE layer 1, experts
8/2, vocab 128) + its README, and the tensor/metadata contract in
`loader-qwen4/qwen4_validate.py` + README (s114 + s681 real-file
fences). Precedent: `engine-synth/engine.rt` (GGUF parse, arena load,
output protocol); its `check.py:parse()` format is followed exactly.

## Interface

```
engine-qwen4/engine_qwen4 <gguf> <token_csv> <gen_count> [--prefill]
```

Output lines (engine-synth protocol): `config ...`,
`step <pos> <tok> <argmax> <top1> <top2>`,
`vals logits <pos> <idx> <logit>`, `gen <i> <tok>`,
`checksum <f>`, `done gen=<n>`. Prompt tokens are fed, the argmax
after the last prompt token is `gen 0`, greedy continuation, EOS
stop (same loop shape as engine-synth). `--prefill` (optional 4th
arg) processes the prompt layer-major (batch scheduling: per layer,
all prompt tokens through PLE/HC/attn/MoE before the next layer)
instead of token-major decode; generation after the prompt is
token-by-token in both modes. Per-token math order is identical, so
outputs must match bitwise — that is the state-equivalence claim
(delta-net conv+S, QSA KV+raw indexer keys, PLE token/conv history
carried identically across the two schedulings). It is NOT a matmat
prefill and makes no speed claim.

## Semantics implemented

Metadata-driven geometry throughout (no hardcoded 35B constants;
fixture geometry = s115 default_config in a GGUF with real tensor
names, except hc_low_rank=32 and PLE heads_per=1 x head_dim=32 so
Q8_0/IQ4_NL ne[0] block divisibility holds; Q4_K expert blocks span
rows in the flat stream at ne[0]=64, engine-synth precedent):

- Hyper-connections replace every norm: residual [hc, hidden],
  embedding repeated into all streams; per sub-block grouped
  RMSNorm per stream (flat [hc_dim] or [hidden,hc] gamma, same flat
  layout), low-rank down scaled 1/hc + SiLU + up = per-stream/
  element sigmoid gate, mixed = mean over streams of
  sigmoid(gate)*normed stream; inject (same normed residual,
  scaled 1/hc) combine: residual += 2*sigmoid(inject)*block_out
  per stream. Final `output_hc_*` mixer is the output norm; no
  `output_norm`. Untied `output.weight` head (tied also accepted).
- Linear layers (recurrent_layers array or full_attention_interval):
  gated delta net — qkv conv (depthwise causal, SiLU), q/k L2-norm
  (x/max(|x|,eps)), v-head h reads q/k head h % nk, decay
  exp(ssm_a * softplus(alpha+dt)) with ssm_a already -exp(A_log),
  beta=sigmoid, delta update, q scaled 1/sqrt(d_state) after the
  update, RMSNorm(ssm_norm) * **sigmoid(z)** output gate (not
  Qwen3.5 SiLU), ssm_out.
- Full attention: doubled Q|gate per head, Q/K RMSNorm, partial
  interleaved M-RoPE (text t=h=w=pos; first rope_dim entries,
  interleaved pairs, tail untouched), GQA, softmax over kept cells
  scaled 1/sqrt(head_dim), sigmoid(gate) on attention output, wo.
- QSA indexer (compress_ratio > 0): raw indexer keys cached per
  token; a block of ratio consecutive tokens scored by one pooled
  key = RMSNorm(mean of raw keys) rotated (partial M-RoPE) to the
  block's first position; score = sum over indexer heads of
  relu(q_h . pooled)/sqrt(idx_dim), q RMSNormed + rotated at query
  pos; keep top indexer_top_k/ratio blocks (ties: lower block
  first) plus the incomplete tail; attention over kept cells only,
  ascending. No compress_ratios metadata = dense attention.
- PLE n-gram layer (one linear layer, optional module): hash rows
  mixed = XOR_j ctx[j]*mult[j] in u64, row = mixed % vocab[h] +
  offset[h], EOS/missing predecessor resets the window; gather
  ple_head_dim*n_heads (must equal hidden — ple_key is [hidden,
  hc_dim] in the contract), key/value projections, grouped norms,
  per-stream gate sigmoid(sign(s)*sqrt(max(|s|,1e-6))) with
  s = key.query/sqrt(hidden), gated value broadcast over streams,
  grouped norm, depthwise causal conv dilated by ngram size +
  SiLU, residual += gated + conv_out, before the layer's attn HC
  mix. Optional per_layer_token_embd.scale multiplies the gather.
- MoE FFN: router softmax top-k renormalised (ties: lower expert
  first), SwiGLU experts, shared expert scaled by
  sigmoid(ffn_gate_inp_shexp . x). Dense FFN fallback
  (expert_count absent/0) also implemented.
- Scalar dequant-on-load dispatch per tensor type: **F32, BF16,
  Q8_0, Q4_K, IQ4_NL** for any tensor (covers the separate
  real-file forms: separate ffn_gate/up_exps Q4_K, BF16
  HC-ffn/indexer/ssm_beta/ssm_alpha/ple_conv1d, Q8_0 HC-attn +
  token_embd/output, IQ4_NL per_layer_token_embd, F32 rest).
  Weights are dequantised once into an f32 arena — synthetic scale
  only, guarded by a named total-element cap.

## Forms supported / rejected (named, never silent)

Supported: separate AND merged tensor forms — `hc_*_down_inject`
(down rows then inject rows), `attn_qkv_gate` (qkv then z),
`ssm_beta_alpha` (beta then alpha), full-attn `attn_qkv`
(q then k then v), `ffn_gate_up_exps` (per expert gate rows then
up rows); merged+separate coexisting rejects "ambiguous". Tied or
untied head; PLE present or absent; QSA ratio or dense; MoE or
dense FFN; recurrent_layers or interval; expert_feed_forward_length
scalar, per-layer array, or absent (derived feed_forward/used);
HC/PLE grouped norms flat or [hidden,hc]; ple_conv1d
[conv_k,1,hc_dim] or [conv_k,hc_dim].

Rejected named: nextn/MTP (`nextn_predict_layers > 0`, no MTP
execution), split GGUF (`split.count > 1` / incomplete inventory),
ggml types Q5_K/Q6_K/F16/I8/others (no dispatch in this candidate),
unknown `qwen4exp.*` metadata keys, unexpected/missing/wrong-dims
tensors, hc <= 1, PLE on a full layer / >1 PLE layer /
ple_head_dim*n_heads != hidden, indexer_top_k % ratio != 0,
ratio pattern violations, token >= vocab, prompt+gen > context,
total elements over the synthetic cap. Tokenizer encoding is not
implemented (token ids in/out; pre=qwen4/qwen35 fence only).

## Files

- `engine_qwen4.rt` — Rattle program (unproved build).
- `build.sh` — unproved build, threads <= 2, paths fixed to this
  worktree (compiler `~/workspace/openrattle-01736db1`).
- `gen_fixture.py` — deterministic GGUF writer; weights taken from
  the s115 reference model (imported read-only from `archive/`),
  emitted in the separate real-file type forms above; variants:
  `--merged`, `--all-f32`, `--no-ple`, `--dense-qsa` (same weights).
- `oracle.py` — independent f64 GGUF parser + dequant (F32/BF16/
  Q8_0/Q4_K/IQ4_NL) + forward from the s115 semantics; same output
  protocol. Shares the spec reading with the engine, so the
  all-F32 fixture is additionally checked directly against s115
  `model.py` (the independent semantics anchor).
- `check.py` — self-test gate (below). `results.txt` — raw output.

## Hypotheses

Written before running the gate (CLAUDE rule 12). All numbers
[VM t1] unless stated; synthetic scale, no speed claim.

- H1 (main fixture vs oracle): separate real-type forms (Q8_0
  embd/output/HC-attn, BF16 HC-ffn/indexer/ssm_beta/alpha/ple_conv,
  IQ4_NL PLE table, Q4_K experts, F32 rest), prompt 2,10,20,30
  gen 20: greedy tokens exact vs f64 oracle, step argmax exact at
  every position, max|dlogit| <= 1e-4 (f32 engine vs f64 oracle;
  engine-synth precedent saw ~1.3e-6 at similar scale, HC/QSA/PLE
  add depth so allow 1e-4), checksum rel diff <= 1e-4. Context
  long enough that QSA actually drops cells (top_k=8, ratio=2:
  kept <= 8+1 of up to 23 cells) and PLE/delta-net state is
  exercised across >20 positions.
- H2 (s115 anchor): all-F32 fixture (same s115 weights, untied
  output = embedding copy) vs s115 `model.py` directly: argmax
  exact at every step, max|dlogit| <= 1e-4 (only f32 rounding of
  weights/activations separates them). This ties HC/QSA/PLE/
  delta-net/MoE semantics to the s115 reference, not just to my
  oracle's reading of it.
- H3 (merged == separate): merged-forms fixture (same weights,
  all-F32 so quantisation cannot mask a layout slip) produces
  gen tokens identical to the separate all-F32 fixture and logits
  bitwise identical (same dequantised values, same math order).
- H4 (prefill equivalence): `--prefill` output on the main fixture
  is bitwise identical to decode-mode output (config/step/vals/
  gen/checksum), proving delta-net/QSA/PLE state equivalence
  across layer-major batch scheduling vs token-major decode.
  Same for a longer prompt (37 tokens, gen 8) where QSA blocks
  complete inside the prompt.
- H5 (variants): `--no-ple` and `--dense-qsa` fixtures each match
  the oracle (argmax exact, max|dlogit| <= 1e-4), and dense-QSA
  logits differ from QSA logits (selection is really dropping
  cells at this context, not a no-op).
- H6 (guards): truncated file, bad magic, Q6_K-retyped expert
  tensor, unexpected tensor, nextn>0 metadata each reject with
  nonzero exit and a named error; no silent token output.
- H7 (build): unproved build succeeds with threads <= 2 in
  < 5 min wall on this VM [VM, build threads 2]; binary runs the
  main fixture gen 20 in < 10 s [VM t1] (synthetic scale sanity,
  not a speed claim).

Pass line: every check.py case as predicted; any silent accept,
argmax mismatch, or bitwise diff where equality is hypothesised
fails the gate.

## Hypotheses checked

Run: `bash build.sh && python3 check.py`, raw output `results.txt`
[VM t1, build threads 2]. All cases PASS. Synthetic scale only —
no real Qwen4 file read, no speed claim; per-layer agreement with
llama.cpp on a real file remains gated on the shard download.

| # | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| H1 | argmax/gen exact vs oracle, max\|dlogit\| <= 1e-4 | gen 20 exact, 23 steps argmax exact, max_abs 6.9e-6 over 2944 logits, checksum rel 2.6e-6; alt prompt max_abs 7.7e-6 | held |
| H2 | all-F32 vs s115 model.py argmax exact, <= 1e-4 | argmax exact 23 steps, max_abs 4.4e-6 | held |
| H3 | merged == separate bitwise | identical stdout (all-F32) | held |
| H4 | --prefill == decode bitwise | identical stdout prompt 4 gen 20 and prompt 37 gen 8; 37-token vs oracle max_abs 7.7e-6 | held |
| H5 | no-ple/dense-qsa vs oracle; dense differs from QSA | no-ple max_abs 1.2e-5; dense max_abs 5.0e-6 (gen stops at eos 127 after 11, both sides); dense-vs-QSA max diff 1.45 | held |
| H6 | named rejects, nonzero exit | truncated, bad magic, Q6_K expert, unexpected tensor, nextn>0, unknown qwen4exp.* key all rc=1 named | held |
| H7 | build < 5 min threads<=2; run < 10 s | build wall 6 s; oracle+engine H1 wall ~1-2 s | held |

Notes: fixture geometry deviates from s115 default only where ggml
block divisibility forces it (hc_low_rank=32, PLE heads_per=1 x
head_dim=32); Q4_K expert blocks span rows in the flat stream at
ne[0]=64 (engine-synth precedent — the strict loader-qwen4
validator rejects that ne[0] fence, real geometry has ne[0] a
multiple of 256; engine flat-stream dequant is correct for both).
One bug found by first run and fixed: scalar
expert_feed_forward_length was routed into the array getter.
