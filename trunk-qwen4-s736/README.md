# s736 — Qwen4 all-F32 residual trunk diff vs llama pos1: per-layer isolation

From s733: all-F32 teacher diff max|dlogprob| 4e-5 at pos0 but
~0.15 at pos1 (prompt1 `2,10,20,30`, teacher-forced along s115
reference), persisting with QSA off (top_k=1024 / compress=0,
identical diffs) and PLE removed (pos1 0.06, still >> f32 noise).
Gate: per-layer llama tensor dump at pos1 vs s115 intermediates;
first diverging component named + fixed, or llama deviation
documented; before tier-B logits diff is trusted beyond ~0.2.

Setup: s727 synthetic fixture (seed 115, hidden=64, 4 layers:
0,1,2 gated-delta recurrent, 3 full attention; PLE at layer 1),
rebuilt all-F32 (same dequantized values, F32 execution) via
s733's `build_variant`. llama.cpp prebuilt b13368 restored per
`docs/LLAMA-RESTORE.md` pin (tarball sha256 verified; the VM copy
was absent). No model download, $0. Per-tensor dump via libllama
`cb_eval` callback in a small C++ harness (`dump.cpp`), decoding
one token per batch (`-ub 1` equivalent), f32 KV, no flash-attn.
s115 intermediates from instrumenting `archive/qwen4-synth-s115/
model.py` in the diagnostic script (no model.py edit unless a fix
lands). Shipped `engine-v20-residue` untouched; Quill s730/s738/
s742 pod work untouched.

## Hypotheses

Written before running any experiment in this lane (CLAUDE rule
12). Metric: max|delta| per named intermediate, llama b13368
all-F32 vs s115 f64, at pos0 and pos1 [VM EPYC-9D25 t1,
synthetic]. "Exact" = max|delta| < 1e-4 (pos0 logits were 4e-5
in logprob). First divergence = earliest component in forward
order whose pos1 delta exceeds 1e-3 while all its inputs are
exact.

- H1 (reproduction): all-F32 teacher max|dlogprob| reproduces
  s733: pos0 < 1e-3, pos1 in [0.10, 0.20]. Why: deterministic,
  same fixture bytes/binary pin; host CPU differs from s733's
  Xeon-8321HC, so f32 rounding may move the 4th decimal, not the
  0.15. If H1 fails, re-base everything below.
- H2 (stateless parts exonerated by pos0): every stateless
  component (embedding, HC mix/combine, MoE, norms, projections,
  delta-net per-token math given state, attention given KV) is
  exact at pos0, because pos0 logits are exact and the trunk is
  a composition — a stateless semantic error would show at pos0
  unless it is exactly cancelled, measure-zero. Corollary: the
  pos1 divergence enters through state written at pos0 (or read
  differently at pos1): delta conv window, delta state S,
  attention KV/idx cache, or PLE history. HC/MoE are not
  suspects despite being named in s733.
- H3 (first divergence is in a recurrent layer, not layer-3
  attention): layers 0-2 run before layer 3, each carries two
  state objects (conv window, S); PLE removal left 0.06, so a
  non-PLE stateful diff exists, and the earliest stateful read
  at pos1 is layer 0's conv/state. Prior: ~60% first divergence
  in layer 0/1/2 delta path, ~25% PLE-only-plus-attention,
  ~15% layer-3 KV path alone. Candidate mechanisms, in prior
  order: (a) conv window order/padding (llama conv state layout
  vs s115 rows oldest..newest, kernel flip); (b) delta rule
  order (decay applied to S before vs after delta write; mem
  read pre/post decay; beta placement); (c) q/k head mapping
  nv->nk (h % nk vs h // (nv/nk)); (d) attention K/V cache
  (rope applied on write vs read, gate split order); (e) PLE
  conv dilation/history or prev-token ctx.
- H4 (single-change fix shape): if the first diverging
  component is an s115 semantic error, one single-change variant
  of that component (from H3's candidate list) makes pos1
  teacher diff < 1e-3 and pos0 stays < 1e-3, and greedy
  prompt1 all-F32 agreement goes 8/16 -> 16/16 (prompt2 already
  16/16, must stay). If no single change does that but the dump
  shows llama contradicting its own qwen4exp.cpp comments/spec,
  verdict is llama deviation, documented with the tensor pair.
- H5 (dump feasibility): libllama `cb_eval` on the prebuilt
  b13368 exposes named intermediate tensors for qwen4exp at
  single-token decode, enough to align at least: per-layer
  residual/HC outputs, linear-attn output, attn output, MoE
  output, final logits. If cb_eval names are too coarse to
  isolate inside the first diverging layer, fall back to
  black-box ablation fixtures (e.g. zeroed state paths via
  metadata/tensor edits) and say so.

Gate: `python3 -I trunk-qwen4-s736/check.py` rebuilds the
all-F32 fixture in a temp dir, builds/runs the dump harness
against the restored b13368, compares per-component deltas at
pos0/pos1, and prints the first diverging component. Raw output
in `results.txt`. Synthetic only; no real-model or speed claim.

## Investigation

All runs [VM EPYC-9D25 t1], synthetic fixture only, raw output
`results.txt` (`python3 -I trunk-qwen4-s736/check.py`). llama
b13368 restored per `docs/LLAMA-RESTORE.md` (tarball sha256
verified, commit `7b923e60a`); source clone same pin for headers
and code read. $0, no model download.

1. **Per-tensor dump works.** `dump.cpp` links the prebuilt
   `libllama.so` and records every named F32 tensor via the
   `cb_eval` callback during single-token decode (561 tensors per
   position, all-F32 fixture, f32 KV, no flash-attn). s115
   intermediates captured by instrumenting the step in the
   diagnostic (model.py untouched for the measurement).
2. **Everything stateful is exact.** At pos0 and pos1, layer 0-2
   delta path matches llama to f32 noise: `hc_mixed`,
   `linear_attn_qkv_mixed`, `conv_output_silu`,
   `q/k/v_conv_predelta`, `beta_sigmoid`, `attn_output`,
   `final_output`, `linear_attn_out`, HC combine, MoE `ffn_out`,
   `l_last` all max|delta| <= 1.4e-4 (most <= 1e-5). Apparent
   diffs in `conv_state_at` / `state_predelta` / `new_state` /
   `gate` are layout only: llama stores conv state
   channel-major, delta state transposed (S[j][i]), and `gate`
   as log-decay; transposed/log comparisons are exact
   (<= 7.4e-7). PLE is inside the exact envelope too
   (`hc_mixed-1` after PLE: 3e-6 at pos1). Delta-net, conv, HC,
   MoE, PLE: exonerated.
3. **First divergence: layer-3 `Qcur-3`/`Kcur-3` at pos1**
   (the only full-attention layer; inputs `hc_mixed-3`,
   `Qcur_normed-3`, `Kcur_normed-3` exact <= 2.4e-5). llama
   `Qcur-3` vs s115: max|delta| 2.92 at pos1, exact at pos0.
   `indexer_q-3` diverges the same way (2.31). Downstream
   `attn_pregate-3` 0.37, logits 0.153 — the s733 residual.
4. **Cause: RoPE pairing.** s115/engine-qwen4 used interleaved
   pairs (2i, 2i+1). llama/ggml MROPE/IMROPE always applies
   NEOX half-split ordering (pair i = entries i, i+rope_dim/2;
   documented in ggml.h at `ggml_rope_multi`: "NEOX ordering is
   automatically applied and cannot be disabled for MROPE and
   VISION"). Applying NEOX rope to llama's own `Qcur_normed-3`
   reproduces llama `Qcur-3` to 1.6e-7 (Kcur: 1.0e-7);
   interleaved gives 2.92/2.51. It is position-dependent but
   stateless, and the identity at pos0 — which is why it looked
   like a stateful trunk diff and survived QSA-off/PLE-off
   ablations. s733's `rope_neox` variant only changed QSA
   selection scoring, not the trunk, so it could not see this.
5. **Fix (small + exact, applied):** NEOX pairing in
   `archive/qwen4-synth-s115/model.py:rope`,
   `engine-qwen4/oracle.py:rope`,
   `engine-qwen4/engine_qwen4.rt:rope_inplace` (+ comments /
   engine README), and `qwen4-synth-gate/reference.json`
   regenerated (prompt1 gen changes at idx8: 85,64,76,...;
   prompt2 unchanged). No other rope implementation exists in
   the qwen4 lanes (grep). Shipped v20 engine untouched (Qwen3
   rope there is a different arch path, not this code).

## Hypotheses checked

| # | Predicted | Measured [VM EPYC-9D25 t1] | Verdict |
|---|---|---|---|
| H1 | pos0 <1e-3, pos1 in [0.10,0.20] | pre-fix pairing: pos0 4.2e-5, pos1 0.15225 | held |
| H2 | stateless exact at pos0; divergence via state | stateless exact, but divergence is stateless position-dependent RoPE (identity at pos0), not state | failed (finding: pos0-exact does not exonerate position-dependent stateless parts) |
| H3 | first divergence in recurrent layer (~60%) | layer-3 Qcur/Kcur/indexer_q RoPE pairing; delta/conv/PLE/HC/MoE exact | failed |
| H4 | single-change fix -> pos1 <1e-3, greedy 16/16 both | NEOX pairing: teacher pos0..10 max 4.4e-5, greedy 16/16 + 16/16 vs llama all-F32 | held |
| H5 | cb_eval dump aligns per-layer components | 561 named tensors/pos, isolation inside layer 3 to the rope op | held |

## Verdict

**s115/engine-qwen4 bug, fixed: RoPE pairing was interleaved;
ggml MROPE/IMROPE (and the real arch) uses NEOX half-split.**
First diverging component named: layer-3 attention/indexer RoPE
(`Qcur-3`, `Kcur-3`, `indexer_q-3`) at pos>=1. After the fix,
all-F32 teacher max|dlogprob| <= 4.4e-5 at pos0..10 and greedy
matches llama 16/16 on both s733 prompts — the ~0.2 tier-B
logits tolerance caveat from s733/s736 is lifted for the
synthetic fixture (real-file tier-B still needs its own gate).
Gates re-run green: `trunk-qwen4-s736/check.py` (5/5),
`qwen4-synth-gate/check.py`, `engine-qwen4/check.py` H1-H6
(rebuilt unproved, oracle+engine+s115 consistent under NEOX).
Synthetic only; no real-model or speed claim.
