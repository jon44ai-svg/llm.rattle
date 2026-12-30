# s725 — Qwen4 split-GGUF (3-shard) mmap tensor resolver

Wave 1 (Jon 2026-12-31: begin implementing Qwen4 support). The real
Qwen4-35B-A3B Q4_K_M is a 3-shard split GGUF (32,897,838,496 B,
882 tensors, split.count=3, split.tensors.count=882; s442/s681).
This dir is the candidate's loader infrastructure: resolve a shard
set into one merged tensor directory and mmap-read tensor/row byte
ranges without loading whole files. No inference, no download (VM
shard download paused by Jon; real-file load is s729, Jon-gated),
synthetic fixtures only — this is not real-model support.

Reused: `loader/gguf/gguf_ref.py` header parser (bounds-checked,
header-prefix mode with file_size) and the s681 real inventory
fixture (`later-qwen-fences-s680-s681/fixture.json`). New: split-set
validation, merged directory, mmap range/row reads, named errors.

## Hypotheses

Written before implementation/tests [VM Xeon-8321HC t1]:

- H1: a synthetic 3-shard set with split.count/no/tensors.count
  metadata resolves to one directory; tensor and row-range reads via
  mmap return byte-exact data for tensors in each shard. Why: gguf_ref
  already parses each shard header; risk is split metadata semantics
  (split.no is 0-based in the real fixture) and offset rebasing.
- H2: the real 882-tensor inventory (histogram F32 324 / Q8_0 304 /
  BF16 133 / Q4_K 120 / IQ4_NL 1) written as 3 synthetic shard
  headers over sparse data accepts, directory count/histogram exact,
  and a PLE-table row range reads without materialising 11.52 GB.
- H3: lone shard 1 rejects named `incomplete-split` with counts
  (mirroring s681), missing shard file rejects `missing-shard`,
  wrong/duplicate split.no rejects `split-mismatch`, duplicate
  tensor across shards rejects `duplicate-tensor`, out-of-range read
  rejects `range` — never a silent partial directory.
- H4: a non-split single GGUF (no split.* keys) accepts as a
  1-shard set, so the candidate has one loader path.
- H5: header-prefix parsing stays RAM-light: only header bytes are
  read (growing prefix, capped), tensor data via mmap pages only.

Gate: `python3 -I loader-qwen4-split/check.py` standalone, no network.

## Hypotheses checked

`python3 -I loader-qwen4-split/check.py` — 15/15 PASS [VM Xeon-8321HC t1].

| # | predicted | measured | verdict |
|---|---|---|---|
| H1 | 3-shard resolve + byte-exact tensor/row reads | 5/5 tensors exact, IQ4_NL row range exact | held |
| H2 | real 882 inventory accepts, histogram exact, PLE row gather sparse | 882 exact, F32 324/Q8_0 304/BF16 133/Q4_K 120/IQ4_NL 1; `per_layer_token_embd.weight` 11,520,258,048 B, row 72 B read via mmap | held |
| H3 | named rejects, no partial directory | incomplete-split / missing-shard / split-mismatch / duplicate-tensor / range / unknown-tensor / bad-header all named | held |
| H4 | non-split single accepts | accepts, byte-exact | held |
| H5 | header-prefix only, mmap data | growing prefix capped 512 MiB; sparse 11.5 GB table row read without materialising | held |

API: `SplitGguf.open_first(path)` / `SplitGguf([paths])`, `.tensors`
name -> TensorRef(dims,type,shard,offset,byte_size,row_bytes),
`.read(name,off,len)`, `.read_rows(name,start,n)`, context manager.
Next: candidate trunk consumes TensorRef ranges (s726/s728); real
shards remain gated on Jon resuming the download (s729).
