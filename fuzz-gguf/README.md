# fuzz-gguf — GGUF parser fuzz (s206)

Engine: `~/workspace/llm.rattle-build/engine_v17` (unproved build),
model `Qwen3-0.6B-Q4_K_M.gguf` (396,705,472 B, ver 3, 310 tensors,
32 KV). Run 2026-12-27 [VM t1], `taskset -c 3`, `--raw --prompt Hi
--gen 1`, per-case timeout 40 s + `RLIMIT_AS` 3.5 GB + CPU limit.
Sibling contention loadavg ~5–8: wall times in `run.txt` are not
quotable; verdicts are.

Method (`fuzz.py`): sparse mutated file — real 8 MB header prefix
(all KV + tensor infos) with byte edits at parsed offsets, zero
tensor data, full length (or truncated). Parser/load validation is
exercised end-to-end; accepted cases generate from zero weights, so
their output is meaningless — verdict only. Clean reject = exit 1
with error, no signal. Accepted = exit 0. Crash = signal,
hang = timeout.

## Result: 125 cases — 109 clean reject, 16 accepted, 0 crash, 0 timeout

- Truncations (13: 0 B … size−1, incl. KV-end and half-file): all
  clean reject. Even size−1 fails at header parse — data extents
  are validated upfront, no partial-load path.
- Magic/version: bad magic, v0/v1/v4/v999/v2^32−1 rejected;
  **v2 accepted** (loads and generates).
- Counts: tensor_count/kv_count 0/±1/huge (2^60) all clean reject
  (missing-tensor or header-parse errors, no giant allocation).
- Architecture string: qwen2/llama rejected with named error;
  huge string length rejected.
- Shape metadata: block_count, embedding/ffn length, head counts
  (incl. non-multiple GQA), key/value length — every mutation
  rejected with a specific message (missing tensor, dims mismatch,
  multiple-of check). context_length=0/1 rejected; 16 and
  2^31/2^32−1 accepted (cap only; KV sized by prompt+gen, no
  giant preallocation observed under the 3.5 GB cap).
- Float metadata: rope.freq_base and rms_epsilon 0/negative/
  NaN/inf all rejected by range checks (0,1e30) / (0,1).
- Tokenizer arrays: tokens/token_type/merges count 0/1/off-by-one/
  2^50 and bad elem type all clean reject. eos_token_id ≥ vocab
  rejected; eos=0 and padding_token_id=2^32−1 accepted (padding
  unchecked, unused on this path).
- Tensor info (tensor0): name/ndims/dims/type/offset mutations all
  clean reject, incl. offset 2^50 and type 99 at header parse.
- Inert metadata accepted as expected: general.name, file_type,
  quantization_version (0 and 99).
- 16 seeded random byte flips in bytes 24–800: 11 clean reject,
  5 accepted (flips landing in string values); no crash.

## Gaps / not covered

- Tensor data itself is zeroed, so corrupt-weight numerics and
  data-region offsets of tensors other than tensor0 are untested.
- Only tensor0's info record mutated; a late tensor with bad
  dims/type relies on the same checks (spot-check owed if loader
  code paths differ per tensor kind).
- No multi-byte structured fuzzing (e.g. consistent-but-wrong
  shape sets that pass dims checks); shape mutations here all
  broke consistency and were caught.
- Accepted huge context_length: verify KV allocation stays
  prompt-sized at gen>1 / long prompt before trusting with
  untrusted files.

Reproduce: `python3 fuzz.py [substring-filter]` (writes
`results.json`; full run ~10 min under contention, mostly
accepted-case loads).

## metadata_probes.py — metadata validation characterization (s236)

Tiny synthetic Qwen3 GGUFs (no model file) run end-to-end
through the engine: 106 cases (8 control / 59 must-reject /
25 gap-accepted / 14 decide-accepted), ~5 s [VM t1]. Pins the
shipped loader's current verdicts, including the gaps where it
has drifted from the reference loaders (duplicates, overlap,
optional-key wrong type, shape fallbacks). Audit + recommended
fix: `docs/GGUF-METADATA-AUDIT.md`. Needs a built engine
(`--engine PATH` / `$ENGINE`, default
`~/workspace/llm.rattle-build/engine_v17`); not in CI.
