# sampler oracle — stop/EOS masking (s161) + sampling (s162)

Repo-only Python reference oracle (pure stdlib, no compiler/model needed).
It defines the behaviour a Rattle sampler must match; no engine files are
edited here. `reference.py` is the oracle, `test_sampler.py` /
`test_stop.py` pin the spec.

## Qwen3 facts used (provenance: `tokenizer/real/results.json`)

Model `Qwen3-0.6B-Q4_K_M.gguf` sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`.

- vocab 151936; token_type counts: normal 151643, control 20,
  user_defined 6, unused 267.
- normal `0..151642`; control `151643..151656` and `151659..151664`;
  user_defined `151657,151658` (tool_call), `151665,151666`
  (tool_response), `151667,151668` (`<think>`, `</think>`);
  unused `151669..151935`.
- `tokenizer.ggml.eos_token_id` = 151645 (`<|im_end|>`),
  `tokenizer.ggml.padding_token_id` = 151654 (`<|vision_pad|>`).
- EOS stop set for the engine: **{151645, 151643}** (`<|im_end|>`,
  `<|endoftext|>`). 151643 and 151645 are control tokens.

`qwen3_token_types()` reconstructs the type array from those counts so
mask tests do not need the GGUF.

## s161 — mask policy + stop/EOS

### Token mask (`build_mask`)

`mask[id] == True` means "cannot be sampled". Rules in order:

1. CONTROL (3) and UNUSED (5) token types are masked.
2. `padding_id`, if given, is masked.
3. `eos_ids` and `allow_ids` override the mask (never masked).

Real-Qwen3 result (`padding_id=151654, eos_ids={151645,151643}`):
**285 masked** = 20 control − 2 EOS-exempt + 267 unused; padding 151654
is already control. 151651 tokens are sampleable. Allowed: all normal,
the 6 user_defined specials (incl. `<think>`/`</think>`), both EOS ids.
Masked: `<|im_start|>` 151644, `<|vision_pad|>` 151654, every unused pad
151669..151935. EOS ids must stay sampleable or generation could never
stop; non-EOS control/user_defined/unused never leak into text.

### Stop conditions (`check_stop`, `StopMatcher`, `generate`)

- **EOS**: if the last generated id is in `eos_ids`, stop immediately.
  EOS stays in the generated id list (`keep_len == len(ids)`), matching
  engine-v3 (it pushes `best` then breaks; decode skips control ids).
- **Stop sequences**: suffix match of any token-id sequence. If several
  match, the longest wins; equal length keeps the first listed. A match
  trims the matched tokens from visible output
  (`keep_len == len(ids) - len(seq)`).
- **Precedence**: EOS is checked before stop sequences. An incomplete
  suffix never stops.
- **Loop (`generate`)**: append sampled token → check stop (EOS, then
  longest stop suffix) → `max_new` cap. `reason` is `"eos"`,
  `"stop"`, or `"max_new"`.
- Empty stop sequences and negative/non-int ids are rejected.

## s162 — sampler pipeline (`sample`)

Order: **mask → temperature → top_k → softmax → top_p → draw.**

- Logits: NaN and `+inf` rejected (`ValueError`); `-inf` allowed and
  treated as zero probability (excluded from candidates). Empty logits
  rejected.
- **Greedy** (`temperature == 0`): lowest-id argmax over unmasked finite
  candidates; ties → lowest index; all masked/`-inf` → error. No RNG is
  required or consumed (matches engine-v3 `argmax_simd` tie-break).
- **Temperature** > 0: `score = logit / temperature`; requires `rng`;
  `temperature < 0`, NaN, or ±inf rejected. Scaling overflow → error.
- **top_k**: `None` or `0` disables; `k >= n` no-op; keep top k by
  `(-score, id)` (lower id wins ties); negative/non-int rejected.
- **top_p**: softmax (float64) over the top-k survivors; sort by
  `(-prob, id)`; keep the shortest prefix whose sequential cumulative
  probability is `>= p` (crossing token included, at least one kept).
  `None` or `1.0` disables; `0 < p <= 1` required.
- **Draw**: inverse-CDF in **ascending token-id order** over surviving
  candidates with unnormalized weights `exp(score - max)`. Draw
  `u = SplitMix64.next_f64()` (top 53 bits / 2^53) iff more than one
  candidate survives; `target = u * total`; first id with `target <
  running_cumsum` wins. Greedy/top_k=1/single candidate consumes no RNG.
- **RNG**: SplitMix64 (state `+= 0x9E3779B97F4A7C15`, mix multipliers
  `0xBF58476D1CE4E5B9`, `0x94D049BB133111EB`, shifts 30/27/31, all
  wrapping u64). Seed 0 vectors: `e220a8397b1dcdaf`, `6e789e6aa1b965f4`.

The reference computes probabilities in float64 on the Python side.
Rattle uses f32; the diff harness compares selections on fixed vectors
(should match exactly except when a draw lands within ~1e-7 of a CDF
boundary — those cases are flagged, not hidden) and probabilities within
tolerance. `golden_lines()` / `python3 sampler/reference.py` prints a
small deterministic vector table for that diff.

## Relation to engine-v3 (integration plan, VM/Quill)

Current engine-v3: single `cfg.eos` from GGUF (151645), greedy argmax
only, no token-type mask, no stop sequences, no temperature/top-k/top-p.
Suggested Rattle slices, keeping greedy default byte-identical:

1. Expose `token_type[]` from the existing GGUF tokenizer validation;
   build the 285-entry mask at load with constants above (metadata-driven
   where possible: control/unused by type, padding by metadata, EOS ids
   {151645,151643}).
2. Mask before argmax/sampling (skip masked ids or set logit `-inf`).
   `<|im_end|>`/`<|endoftext|>` stay sampleable; think/tool specials
   stay allowed.
3. Replace the single `cfg.eos == best` check with the EOS set plus a
   suffix stop-sequence matcher; trim stop sequence tokens from output.
4. Optional sampling flags (e.g. temp/top-k/top-p/seed) behind a
   non-default flag so default greedy runs stay bit-identical; implement
   SplitMix64 and the pipeline above.
5. Diff harness on VM: fixed logits/seed vectors from `golden_lines()`,
   plus a real-logits run comparing oracle selections; record mismatch
   counts (expect 0 on non-boundary vectors).

## Gate and evidence

Local/GH Actions command (stdlib only):

```
python3 -m unittest discover -s sampler -p 'test_*.py' -v
```

- [GH Actions] run 52026243853 (workflow_dispatch of the branch,
  python job, Python 3.12, 2026-12-26T23:39:50Z): **success** —
  `sampler oracle tests (s161/s162)` step success, **Ran 27 tests in
  21.728s, OK**. All existing python-gate steps also green.
- Proposed `ci.yml` python-job line for coordinator (`.github` stays
  coordinator-owned tonight):
  `- run: python3 -m unittest discover -s sampler -p 'test_*.py' -v`

## Files

- `reference.py` — oracle: `SplitMix64`, `build_mask`,
  `qwen3_token_types`, `argmax_greedy`, `rank_candidates`,
  `top_k_filter`, `top_p_filter`, `sample_from_scores`, `sample`,
  `StopMatch`, `check_stop`, `StopMatcher`, `generate`, `golden_lines`.
- `test_sampler.py` — RNG vectors, Qwen3/synthetic masks, greedy/tie,
  top-k/top-p boundaries and ordering, inverse-CDF mapping, RNG
  consumption, empirical distribution, temperature, determinism,
  validation.
- `test_stop.py` — EOS set, stop-sequence suffix/longest/tie/precedence,
  incremental matcher, generation loop, mask+stop interaction.

Non-goals: no real-model logits benchmark (needs VM/model), no Rattle
engine edits, no fake proof claims.
