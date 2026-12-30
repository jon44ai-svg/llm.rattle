# s727 — Qwen4 synthetic fixture + correctness gate (wave 1)

Jon authorized Qwen4 MoE implementation 2026-12-31. This lane is the
**synthetic gate only**: a scaled `qwen4exp` GGUF fixture at the s115
geometry (`archive/qwen4-synth-s115/model.py` `default_config`, seed
115), an f64 reference computed from the **dequantized** fixture
weights, and `check.py`, which validates the fixture against
`loader-qwen4/qwen4_validate.py`, checks the reference, and — when the
trunk candidate exists at `../engine-qwen4/engine_qwen4` (lane s726) —
compares candidate logits/greedy against the reference. **Not
real-model support, no speed claim.** No downloads; VM RAM tight, the
fixture is tiny by construction.

Gate: `python3 -I qwen4-synth-gate/check.py` (from repo root; also
works from inside the dir). Standalone pass requires fixture +
validator + reference + negative controls; a missing candidate is
reported plainly as pass-with-note, never silently skipped.

## Geometry (s115 default_config, unchanged)

hidden=64, hc=4, hc_low_rank=16, layers=4 (L L L F, interval 4, PLE
on layer 1), heads 4 / kv 2, head_dim 32, rope_dim 16 sections
[3,3,2,0] base 10000, ssm nk=2 nv=4 d=16 conv_k=4, experts 8 used 2
inter 64 shared 64, indexer heads 2 dim 32 top_k 8 compress 2, PLE
ngram 3 heads_per 2 head_dim 16 conv_k 3 eos 2, vocab 128, seed 115.
Weights are the s115 `Model` weights verbatim (imported read-only),
exported under real `qwen4exp` tensor names/metadata in the
**separate** real-file forms (separate hc down/inject, attn_q/k/v,
attn_qkv + attn_gate, ffn_gate/up/down_exps; merged only where the
real file merges: `ssm_beta_alpha`). Flat `[hc_dim]` HC norms,
no `feed_forward_length` (MoE form), no nextn block.

## Type pattern and forced deviations (predicted, to verify)

Target real-file pattern: token_embd + output Q8_0 untied, experts
Q4_K, HC/indexer/ssm_beta_alpha BF16, PLE table IQ4_NL, rest F32.
Geometry vs ggml block rules (`loader/gguf/gguf_ref.py`
`tensor_byte_size`: ne[0] must divide the block size; validator kind
fences in `loader-qwen4/qwen4_validate.py`) forces deviations —
each is documented here, not hidden:

1. **Experts Q8_0, not Q4_K.** Expert gate/up ne[0]=hidden=64,
   down ne[0]=inter=64; Q4_K block is 256. Flat-stream spanning
   (engine-synth precedent) is rejected by gguf_ref/validator and
   by ggml. Q8_0 (block 32) is the closest legal type.
2. **PLE table F32, not IQ4_NL.** Table ne[0]=ple_head_dim=16;
   IQ4_NL block is 32. Validator ple_table kinds are F32/I8/IQ4_NL;
   F32 chosen (I8+scale is not a real-file form). Candidate needs
   an F32 PLE-table path for this gate, or a future geometry bump
   (ple_head_dim=32 breaks ple_key input = hidden at this scale).
3. **Non-expert matvec Q8_0, not F32** (attn_q/k/v/output,
   attn_qkv, attn_gate, ssm_out, shared-expert gate/up/down,
   ple_key, ple_value): validator matvec fence is
   Q4_K/Q5_K/Q6_K/Q8_0 only, matching the real file (Q8_0
   non-expert matvec, s681). F32 would reject.
4. **HC norms F32** (validator fence), HC down/up/inject BF16 as
   targeted. Indexer projections BF16, `ssm_beta_alpha` BF16
   merged (beta rows then alpha rows), router + shexp gate +
   conv/dt/a/norms F32 as targeted.
5. **Untied output**: s115 ties logits to tok_embd; the real file
   is untied, so `output.weight` (Q8_0) is generated separately
   (Random(116), gauss scale 0.2, same scale as tok_embd) and the
   reference logits use it. Deviation from s115 semantics, per
   task; everything else is s115 verbatim.
6. **context_length=256** (s115 has none; real is 1048576) so a
   naive candidate KV allocation stays tiny. Tokenizer block is
   synthetic (gpt2/qwen4, 128 placeholder tokens, bos 1, eos 2 =
   PLE eos); encoding is not exercised, token ids are fed raw.
   `ple_conv1d` is BF16 (real-file form per s681), not F32.
7. **PLE head offsets made non-overlapping** (found by running the
   validator after H1-H7 were committed): s115 offsets are 97
   apart with head vocab sizes 89/102/115/128, so ranges overlap;
   the real file and validator require disjoint ranges. Sizes and
   multipliers kept, offsets cumulative [0,89,191,306], table
   419 -> 434 rows (15 appended rows, Random(117) gauss 0.3).
   Reference uses the same offsets/table.

Q4_K and IQ4_NL quantizer/dequantizer pairs are still implemented
and roundtrip-tested in `fixture.py`/`check.py` (wave-1 kernels
lane needs them; the fixture geometry just cannot carry them).

## Reference + tolerance

Reference = s115 forward (f64) with every weight replaced by its
dequantized fixture value, so candidate comparison is
exact-up-to-f32: no quantizer error in the gate. Fixed prompts:
`2,10,20,30` (gen 16) and `2,7,99,5,64,1` (gen 16; crosses PLE
eos-cut and QSA block completion). Saved in `reference.json`
(regenerable: `python3 -I qwen4-synth-gate/fixture.py`).

Tolerance: **argmax exact at every step** (prompt + generated),
greedy sequence exact, and **max|dlogit| <= 1e-3** over all
positions/vocab. Justification: candidate is f32 (engine-synth
precedent gate is 1e-4 relative); activations here are O(1)-O(10),
~4 layers of f32 rounding gives ~1e-5..1e-4 absolute logit error;
1e-3 is 10x headroom yet far below typical top-2 gaps (reported by
the gate; if a gap < 2e-3 the argmax check is the binding one and
the gate says so). Checksum compared at 1e-3 relative as a
secondary signal only.

Candidate CLI (s726 trunk): `engine_qwen4 <gguf> <token_csv>
<gen_count>`, engine-synth output format (`config`/`step`/`vals
logits`/`gen`/`checksum` lines). Prefill==decode equivalence is
probed (`--help`, then a `--prefill` arg attempt) and reported
not-available if unsupported — never assumed.

Negative controls: truncated fixture and wrong-arch
(`qwen35moe`) fixture must reject named by the validator now, and
by the candidate (nonzero exit) when present.

llama.cpp cross-check: prebuilt b13368 at
`~/workspace/tools/llama.cpp-prebuilt/llama-b13368` — check
qwen4exp arch support (strings/version); load the fixture only if
supported and RAM-safe (it is ~1 MB). Logits comparison only if it
actually runs; otherwise the exact error is recorded.

## Hypotheses

Written before running the gate (CLAUDE rule 12).

- H1 (fixture validates): the GGUF built by `fixture.py` passes
  `loader-qwen4/qwen4_validate.validate` with recurrent
  (1,1,1,0), ple_layer=1, tied=False, quant_types exactly
  (BF16, Q8_0). Risk: transcription slip in tensor names/dims or
  metadata group (PLE 9 keys, compress_ratios [0,0,0,2]).
- H2 (deviations are exactly the forced set): no deviation beyond
  the six documented above is needed to pass the validator; in
  particular Q4_K experts / IQ4_NL PLE table are impossible at
  this geometry (ne[0] 64/16 vs blocks 256/32), not merely
  inconvenient.
- H3 (quantizers exact): Q8_0/Q4_K/IQ4_NL/BF16
  dequant(quant(w)) roundtrips within each format's step bound on
  deterministic test vectors, and dequantizing the written fixture
  bytes reproduces the reference weights bit-exactly (f64 of the
  stored values).
- H4 (reference sane + deterministic): regenerating
  `reference.json` is byte-identical; greedy generations are
  non-degenerate (not a single repeated token) for both prompts;
  min top-2 logit gap over steps > 2e-3 so the argmax gate is
  meaningful at f32.
- H5 (negative controls reject named): truncated fixture rejects
  in gguf_ref/validator naming truncation/offset; wrong-arch
  fixture rejects naming `general.architecture`. No silent accept.
- H6 (candidate-absent path honest): with no
  `../engine-qwen4/engine_qwen4`, `check.py` still validates
  fixture+reference+controls and exits 0 with an explicit
  candidate-missing note; it does not claim candidate correctness.
  If the candidate appears, argmax-exact + max|dlogit|<=1e-3 is
  the pass bar (untested until s726 lands — stated, not assumed).
- H7 (llama.cpp): b13368 either (a) contains qwen4exp and loads
  the fixture, in which case its greedy/logits should match the
  reference up to f32 if our semantics match llama.cpp's, or
  (b) rejects with a named arch/metadata error, recorded verbatim.
  A semantics mismatch (loads, different argmax) is a finding
  about s115-vs-llama.cpp semantics or our export, not something
  to paper over.

## Hypotheses checked (s727, `check.py` [VM t1], ~5 s standalone)

- H1 held: validator accepts; recurrent (1,1,1,0), ple_layer=1,
  tied=False, quant_types=(BF16,Q8_0), vocab=128, ple_rows=434,
  110 tensors, fixture 843,840 bytes sha256 c232d25d211d3bc0...
  (regenerated by check.py; fixture.gguf itself is gitignored).
  First attempt rejected on overlapping PLE head ranges — that is
  deviation 7, found by the validator, not predicted in H1.
- H2 held with deviation 7 added: Q4_K experts (ne[0]=64<256) and
  IQ4_NL PLE table (ne[0]=16<32) are impossible under
  gguf_ref/validator block rules; experts Q8_0, PLE table F32,
  non-expert matvec Q8_0, HC norms F32, untied output, ctx 256,
  ple_conv1d BF16. No other deviation needed. Candidate (s726)
  must therefore dispatch Q8_0 experts + F32 PLE table at this
  geometry, or the geometry must grow (hidden>=256 for Q4_K
  experts, ple_head_dim>=32 for IQ4_NL) in a later gate.
- H3 held: Q8_0/BF16/IQ4_NL/Q4_K/F32 roundtrips within bounds
  (max_err 2.8e-3/7.0e-3/7.3e-2/5.2e-2/9.0e-8 on seeded vectors);
  fixture bytes dequantize to exactly the reference weights.
- H4 held: reference deterministic, reference.json matches
  regeneration; gen non-degenerate both prompts
  ([2,10,20,30] -> [61,63,17,5,69,39,16,85,1,108,42,21,105,84,76,46],
  [2,7,99,5,64,1] -> [110,43,95,126,12,60,49,26,53,12,13,111,19,38,66,78]);
  min top-2 gaps 0.00374 / 0.00739 > 2e-3, so argmax-exact is
  meaningful at the 1e-3 max|dlogit| tolerance.
- H5 held: truncated rejects naming tensor beyond file size;
  wrong-arch rejects naming general.architecture. No silent accept.
- H6 held: candidate absent -> explicit NOTE, exit 0, no candidate
  claim. Candidate-present path exercised against a fake candidate
  emitting reference format (argmax/gen/logits/negatives/prefill
  probe all PASS); real s726 binary still untested — the gate
  will judge it when it lands at ../engine-qwen4/engine_qwen4.
- H7 partly held, with a finding: llama.cpp b13368 (1.2.0-dev,
  commit 7b923e60a, 145 qwen4exp strings in libllama.so) loads and
  runs the fixture (needed tokenizer.ggml.merges=[] +
  ignore_merges=true; without merges: "cannot find tokenizer
  merges in model file"). Via llama-server /completion with raw
  token-id prompts, temperature 0: greedy agrees with reference
  7/16 (prompt1, diverges gen idx7/pos11: llama 64 vs ref 85) and
  6/16 (prompt2, diverges idx6/pos12: llama 51 vs ref 49) — i.e.
  exact through HC/SSM/PLE/MoE/dense-attention positions, diverging
  once QSA top-k selection binds (top_k=8, compress=2). A dense
  variant (indexer_top_k=1024, same weights) agrees far longer
  (15/16 prompt1 vs dense reference), isolating the divergence to
  QSA selection semantics: s115 selection (pooled-mean indexer
  keys, rope at block start, top top_k/ratio blocks + tail) does
  not match llama.cpp b13368 exactly. Which side matches the real
  model is unresolved — coordinator/trunk decision; do not treat
  reference==llama beyond the dense regime. Rerun:
  QWEN4_GATE_LLAMA=1 python3 -I qwen4-synth-gate/check.py.

Gate verdict: PASS standalone (fixture+validator+reference+
controls), candidate pending s726, QSA-semantics divergence vs
llama.cpp flagged above. Synthetic gate only; no real-model
support, no speed claim.
