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
