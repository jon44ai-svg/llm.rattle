# GGUF metadata validation audit (s236)

Scope: shipped **engine-v17** loader copy — `parse_header`
(`engine-v17/engine.rt:275`), typed getters (`:369`), and
`validate_qwen3` (`:513`) — against the two reference loaders
(`loader/gguf/gguf_ref.py`, `loader/gguf-rattle/gguf_parse.rt`),
the s206 engine fuzz (`fuzz-gguf/`, 125 cases), and the s220 CI
smoke (`tools/check_fuzz.py`). Queue item (QUEUE-BATCH2 #10):
discharge `eps > 0` and shape guards (`rows%64/32`, `cols%256`)
at load instead of per-kernel requires.

Method: `fuzz-gguf/metadata_probes.py` builds tiny synthetic
Qwen3 GGUFs (1 layer, H=256, zero weights, 262-token byte vocab)
and runs the engine end-to-end per case — **106 cases: 8 control,
59 must-reject, 25 gap-accepted, 14 decide-accepted, 0 failures,
0 crashes** [VM t1], ~5 s total, no model file needed. `gap` =
accepted today, should reject; `decide` = accepted, strict-vs-
compatible is a policy call. Both are pinned as characterization
tests: fixing the loader flips `gap` cases to `reject` in the
script, deliberately.

Headline: **`eps > 0` is already discharged; shape guards are
not, and the engine loader has drifted from both reference
loaders** on duplicates, tensor overlap, and optional-key typing.
No engine change in s236 (audit + tests only; notebook rule 11
not triggered).

## Already discharged at load (verified by probes)

- `layer_norm_rms_epsilon` required, FLOAT32 only, in (0, 1):
  0 / 1 / negative / NaN / inf / f64-typed / missing all reject;
  denormal-tiny and 0.999 accept. Same shape for
  `rope.freq_base` in (0, 1e30): 1e29 accepts, 1e30 rejects.
- `general.architecture` required, exactly `"qwen3"` (wrong
  value, wrong type, invalid UTF-8, missing all reject).
- Required u32 dims (`context/embedding/block/ffn/head_count/
  head_count_kv/key_length`): missing, wrong type, or zero
  reject — including `head_count_kv`, which some converters omit
  when it equals `head_count` (compatibility note, currently a
  hard reject).
- GQA: `head_count % head_count_kv == 0`, kv ≤ q. `key_length`
  even. Correctly-typed `value_length` / `rope.dimension_count`
  must equal `key_length` (partial RoPE unsupported).
- Exact tensor set: every expected tensor present with exact
  dims and type class (F32 norms, Q4_K/Q6_K matvec; F16/Q8_0
  rejected by name), no extras, tied vs untied `output.weight`
  both handled. Dims product / byte-size overflow rejects.
- Header: magic, version 2–3, count caps, unknown metadata type,
  nested arrays, array count > 10M, alignment power-of-two
  ≤ 4096, tensor offsets aligned and extents within file.
- Tokenizer: tokens/token_type/merges required arrays with exact
  elem types, counts consistent, tokens ≤ vocab rows, merges
  non-empty / resolvable / non-duplicate, token_type in range,
  duplicate normal symbols reject, bos/eos < vocab rows.

## Gaps (accepted today; probe category `gap`)

### P1 — duplicates and overlap: engine ≠ reference loaders

`find_kv` / `find_tensor` return the **first** match and nothing
checks for a second. Both reference loaders reject duplicate
metadata keys (`gguf_ref.py:205`, `gguf_parse.rt:401`), duplicate
tensor names (`:219`, `:424`), and overlapping tensor extents
(`:248`, `:483`); the engine accepts all three:

- Duplicate `eps` (valid first, 0.0 second), duplicate
  `general.architecture` (`qwen3` then `llama`), duplicate
  `general.alignment` (32 then 3) — accepted, first wins.
  Reversed order rejects, so validity is order-dependent.
- Duplicate `output_norm.weight` with wrong dims second —
  accepted and ignored (the no-extras check passes because the
  name is expected). Bad-first rejects.
- All tensor offsets = 0, or `attn_q` aliased onto
  `token_embd` — accepted; weights silently alias. No crash
  (extents are in-file), wrong numerics.

Fix is mechanical: port the duplicate + overlap checks from
`gguf_parse.rt` into `parse_header`. O(n²) over ~32 KV / ~310
tensors is fine.

### P1 — optional known keys: wrong type silently ignored

The getters return `None` for both *missing* and *wrong type*,
and optional-key sites treat `None` as absent. Present-but-
wrong-typed keys that are silently dropped (all probe-verified
accepted): `value_length` and `rope.dimension_count` as strings
(so a partial-RoPE file with a mistyped key loads as full RoPE),
`tokenizer.ggml.model` / `.pre` as u32, `bos_token_id` /
`eos_token_id` as strings (bos/eos become None), `add_bos_token`
as u32, `general.alignment` as string (falls back to 32 — if the
file was actually laid out at another alignment, offsets then
fail or, worse, coincidentally pass). `gguf_parse.rt` already
has the right shape: `opt_u32/opt_str/opt_bool` (`:579`) error
on present-but-wrong-type, `None` only when absent. Port that
distinction; keep missing-optional acceptance (see Decide).

Related: semantic keys the engine does not implement are
ignored without a word — `qwen3.rope.scaling.factor`,
`qwen3.attention.sliding_window`, `tokenizer.ggml.add_eos_token`
all load and generate with different semantics than the file
declares. Unknown keys in general are fine (forward compat);
*known-but-unimplemented* keys should reject or warn by name.

### P2 — shape guards are dispatch conditions, not load checks

The queue item's `rows%64/32`, `cols%256` are **not** discharged
at load. Consistent-but-nonstandard shape sets load and run via
fallbacks (probe-verified): H=128 (cols not multiple of 256),
ffn=160 (gate rows not multiple of 64), d=2 (`attn_output`
ne[0]=2, not block-divisible — parser checks total elems %
256, reference loader checks ne[0] % block, `gguf_ref.py:131`),
d=6 (scalar attention path). This is safe today only because
every kernel site re-checks and falls back. Two honest options:
(a) loader rejects shapes outside the fast-path envelope
(H/ffn/q_out/kv_out multiples of 256, d=128) — but that narrows
"metadata-driven dims" (CLAUDE rule 10) to the shapes we bench;
or (b) keep fallbacks and state the envelope as a tested
contract (probes above + a fallback-vs-fast-path memcmp).
Either discharges the obligation; silently relying on per-site
checks does not. Note the real Qwen3-0.6B shapes satisfy the
strict envelope, so (a) costs nothing for the shipped model.

### P2 — id/context semantics

- bos/eos are checked `< vocab rows`, not `< tokens`: bos=400
  with 262 tokens / 512 rows accepts (and with `add_bos` would
  insert a non-token id). `gguf_parse.rt` additionally checks
  the bos/eos token string is non-empty.
- `context_length` up to 2³²−1 accepts; it is a cap only and KV
  is prompt-sized in v17 (s206), but any candidate that
  preallocates by context must re-verify.
- BOOL byte 2 accepts as true (`gguf_ref.py:179` rejects
  non-0/1). Invalid-UTF-8 unknown metadata key accepts
  (reference loaders reject invalid UTF-8 in keys/names).

## Decide (accepted; pin the policy, either way)

Missing optional keys (alignment, value_length,
rope.dimension_count, tokenizer model/pre, bos/eos, add_bos) —
accept, matches converter variance. Vocab rows > token count
(padded embeddings) — accept, documented in both loaders.
eos = normal token, `padding_token_id` unchecked/huge,
`general.file_type`/name/chat_template unread or wrong-typed,
unknown keys, GGUF v2, tensor order shuffled, data gaps,
trailing bytes, duplicate special symbol (first wins in
`find_special`; duplicate *normal* symbols reject). None of
these crash; each is pinned in the probe script so a future
strictness change is a deliberate diff.

## Test-coverage gaps this closes / leaves

- s206 mutated single fields of the real header and tensor0
  only: no duplicates, no overlap, no optional-wrong-type, no
  consistent shape sets — exactly the P1/P2 classes above.
- s220 CI smoke runs the *Python* parser on a tiny GGUF, not
  `validate_qwen3`; it cannot catch engine-copy drift.
- `loader/gguf-rattle/check_qwen3.py` tests the reference
  Rattle loader, which is stricter than the engine copy — green
  there says nothing about the shipped path.
- `metadata_probes.py` is the engine-path characterization
  suite. It needs a built engine binary, so it is not in CI
  (python job has no compiler); run it beside s206 after any
  loader change. Left open: corrupt tensor *data* numerics and
  huge-context KV sizing at gen>1 (s206 gaps, queue batch2 #11).

## Recommended fix candidate (one transform, gen_sha-gated)

1. Duplicate metadata key / tensor name reject; tensor extent
   overlap reject (port from `gguf_parse.rt`).
2. `opt_*` getters: present-but-wrong-type rejects for every
   known optional key; known-but-unimplemented semantic keys
   (rope scaling, sliding window, add_eos) reject by name.
3. Shape policy (a) or (b) above, stated in the candidate
   README; bos/eos < tokens; BOOL ∈ {0,1}; UTF-8 keys/names.
4. Gate: probe `gap` cases flip to reject, `control`/`decide`
   unchanged, s206 corpus still clean-rejects, valid model
   pp128/gen128 `gen_sha 6f9867799d6f` identical.
