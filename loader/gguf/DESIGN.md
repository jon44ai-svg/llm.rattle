# GGUF loader for llm.rattle — design (2026-12-26 overnight)

Target: Qwen3 small (0.6B/1.7B class) Q4_K_M GGUF, loaded by a Rattle
program on x86-64 Linux. Companion executable spec:
[`gguf_ref.py`](gguf_ref.py) + [`test_gguf_ref.py`](test_gguf_ref.py)
(synthetic Qwen3-shaped file built in `/tmp`, all tests pass — see §7).
No model was downloaded; no Rattle code is written yet. This document
is the plan plus the stdlib facts it rests on, verified by grep in
`~/workspace/openrattle-01736db1` (commit `01736db1`).

## 1. GGUF v3 format, as the parser must see it

All integers little-endian. No alignment padding inside the header
sections; strings are `u64 len` + raw UTF-8 bytes, no NUL terminator.

```
header:        magic "GGUF" (4 B) | version u32 (=3; 2 also seen)
               tensor_count u64 | metadata_kv_count u64
metadata KV ×N: key string | value_type u32 | value
tensor info ×M: name string | n_dims u32 (0..=4) | dims u64[n_dims]
               ggml_type u32 | offset u64   (relative to data start)
padding:       zeros up to `general.alignment` (default 32)
tensor data:   each tensor at data_start + offset, offset % alignment == 0
```

Version notes: v1 used u32 counts — reject it explicitly rather than
misparse. Big-endian GGUF exists in gguf-py (magic byte-swapped);
llama.cpp-produced Qwen3 files are LE — reject BE with a clear error
for now. v2 and v3 have identical layout for everything we read.

Metadata value types (`gguf_metadata_value_type`): 0 UINT8, 1 INT8,
2 UINT16, 3 INT16, 4 UINT32, 5 INT32, 6 FLOAT32, 7 BOOL (1 byte,
must be 0/1), 8 STRING, 9 ARRAY (`elem_type u32`, `len u64`, then
elements; nested arrays illegal), 10 UINT64, 11 INT64, 12 FLOAT64.

Tensor dims are ggml `ne[]`: innermost/contiguous dimension first,
i.e. reverse of PyTorch shape. A Qwen3 `attn_q.weight` of shape
[2048, 1024] (out, in) is stored `dims=(1024, 2048)`. Byte size:
`ne[0]` must be divisible by the type's block element count;
`size = (ne[0]/block_elems)*block_bytes * ne[1] * ne[2] * ne[3]`.
Types a Q4_K_M Qwen3 actually contains: Q4_K (12; 256 elems/144 B),
Q6_K (14; 256/210 — typically `token_embd.weight` and some
`ffn_down`), F32 (0; norms), sometimes Q8_0 (8; 32/34) or F16/BF16.
`gguf_ref.py` carries a table of 20 known ids and rejects unknown
ones instead of guessing a size — an unknown type means we cannot
bounds-check the file, so it is a hard error, not a skip.

Qwen3 metadata the engine will need (keys verified against the
llama.cpp converter conventions; values in the synthetic file):
`general.architecture="qwen3"`, `general.alignment`,
`general.file_type`, `qwen3.{context_length, embedding_length,
block_count, feed_forward_length, attention.head_count,
attention.head_count_kv, attention.key_length (head_dim),
attention.layer_norm_rms_epsilon, rope.freq_base}`, and the
tokenizer block `tokenizer.ggml.{model="gpt2", tokens[],
token_type[], merges[], bos_token_id, eos_token_id}`. Note
`head_count * key_length` need not equal `embedding_length` on
Qwen3 (0.6B: 16×128=2048 vs embd 1024) — never derive one from the
other. Tensor names: `token_embd.weight`, per layer
`blk.N.{attn_norm,attn_q,attn_k,attn_v,attn_q_norm,attn_k_norm,
attn_output,ffn_norm,ffn_gate,ffn_up,ffn_down}.weight`,
`output_norm.weight`, and `output.weight` which is *absent* when
embeddings are tied (0.6B/1.7B) — loader must treat missing
`output.weight` as "use token_embd", not as corruption.

Two scale facts drive the design:

- **Tokenizer arrays dominate metadata.** Qwen3 vocab is 151,936;
  `tokens` + `merges` are ~300k strings, several MB of header.
  Materialising them as owned `String`s at load is wasteful and, in
  a proved program, a large proof/alloc surface. The Rattle loader
  therefore *indexes* KV pairs (key span, type, value span) in one
  pass and decodes scalars/strings on demand; array values are
  walked lazily by the tokenizer when built. (Python reference
  materialises eagerly — known, deliberate divergence.)
- **Tensor count is small** (28 layers × ~11 + 3 ≈ 311 for 0.6B).
  A `Vec<TensorInfo>` with owned names is fine.

## 2. What Open Rattle stdlib actually provides (grep-verified)

Paths relative to `~/workspace/openrattle-01736db1/rattle/library/`.

| Need | Facility | Evidence |
|---|---|---|
| Open file | `std::fs::File::open(path)` (`#[partial] #[unconfined]`, io-clause contract) | `std/src/fs/file.rt:58` |
| File size | `File::metadata()` → `Metadata::len() -> u64` | `std/src/fs/file.rt:98`, `std/src/fs/status.rt:152` |
| Sequential read | `io::Read` for `File`: `read`, `read_exact`, `read_to_end`, `read_vectored` | `std/src/fs/file.rt:224-254` |
| Positional read | `std::os::unix::fs::FileExt::{read_at, read_exact_at}` (pread64 under the hood, position untouched) | `std/src/os/unix.rt:50`, `std/src/fs/file/offsets.rt` |
| Seek | `io::Seek` for `File` | `std/src/fs/file.rt:301` |
| CLI path | `std::env::args()` | `std/src/env.rt:47` |
| LE decode | `u32/u64/f32::from_le_bytes([u8; N])`, `const fn` | `core/src/num/bits.rt`, `core/src/num/float_parts.rt:74` |
| Checked arithmetic | `checked_add/mul` on integer types | `core/src/num/` (used throughout) |
| Bounds-checked slicing | `slice.get(range) -> Option<&[u8]>` | `core/src/slice/index.rt` |
| Fallible allocation | `Vec::try_reserve[_exact] -> Result<(), AllocError>` | `alloc/src/vec/editing.rt:56`, `growing.rt:25` |
| UTF-8 validation | `str::from_utf8`, `String::from_utf8` | `std/src/string/decoding.rt`, `lossy.rt:14` |
| Page-aligned arena | `mapped::Mapped` allocator: anonymous pages, zeroed, freed by unmap, align ≤ 4096 | `mapped/README.md`, `mapped/src/lib.rt` |
| **File mmap** | **Does not exist.** `grep -ri mmap library/std/src library/std/specs` → nothing. `mapped` maps anonymous memory only (`core::operations::{map_pages, unmap_pages}`), no fd, no `MAP_SHARED/PRIVATE` file backing. | grep, 2026-12-26 |

Caveats from `std/README.md` that shape the loader: `File` carries
a ghost IO claim — under a claim only `File::open/create` and
`OpenOptions::open` (default mode) may open, and reads go through
`fs::logged::Logged` or, if the claim allows all reads,
`fs::logged::Stream`/`Accessor`. An unconfined `main` (the Tier-0
shape so far) can use plain `Read`/`FileExt` directly. Also, some
`Read` default methods (`read_exact`, `read_to_end` loops) are
documented as not proved to terminate / may panic by contract —
for a proved loader prefer explicit `read_at` loops we control, or
accept `#[partial]` at the IO boundary and keep the *parser* total.
That split is the design: **IO shell partial, parser total.**

## 3. mmap vs read — decision

llama.cpp mmaps the GGUF and points kernels straight into the
mapping. We cannot: no file-mmap in std (above), and adding one
means a new syscall wrapper in `os::linux` plus logic signatures
(`logic/linux/signatures`) plus specs — trusted-base-adjacent work,
not an overnight slice, and it would need its own soundness story
(what does the proof assume about file contents changing under the
mapping?).

So: **read into owned memory**, in two phases.

1. **Header phase.** `metadata().len()` for file size; read a
   bounded prefix (start 1 MiB, grow ×2 up to file size) with
   `read_exact_at`, parse header+KV index+tensor table from the
   prefix. Parsing from a prefix is safe because the parser is
   bounds-checked and reports "truncated at offset X" — if X is
   within the file, grow and retry; the tokenizer arrays mean the
   real header is several MB, so expect 2-3 growths. (Simpler
   alternative for the first version: read the whole file. Correct
   but doubles peak RAM if weights are then copied into an arena;
   acceptable for 0.6B Q4_K_M ≈ 0.4 GB on this VM, not for 1.7B
   ≈ 1.1 GB under tight RAM. Prefix-read is ~20 lines more; do it.)
2. **Weight phase.** Allocate one arena sized to the tensor-data
   section via `mapped::Mapped` (page-aligned base, zeroed,
   returned to the OS on drop) and `read_exact_at` each tensor
   (or the whole data section in one call) into it. Tensor offsets
   are 32-aligned in-file and the arena is page-aligned, so every
   Q4_K/Q6_K block (144 B / 210 B) lands 32-aligned — what the
   maddubs kernel wants for aligned vector loads, and what a plain
   `Vec<u8>` does **not** guarantee (alignment 1). If `Vec<T, A>`
   with a custom allocator proves awkward in the dialect, fallback
   is `Vec<u64>` backing (8-aligned) — still fine for unaligned
   ymm loads, just not 32.

Cost vs mmap: one full copy of the weights at startup (page-cache
read, ~0.4-1.1 GB memcpy-class work, sub-second to seconds) and RAM
resident instead of page-cache-shared. For Tier-0/1 single-process
inference that is acceptable; revisit only if load time or RAM
becomes the measured bottleneck, at which point file-mmap in std
is an upstream-sized project to propose, not a local hack via FFI
(an FFI mmap would punch through the proof story — the whole point
of llm.rattle is that it doesn't).

## 4. Parser design (the proved core)

Pure function, no IO, no panics on hostile input:

```
parse_header(bytes: &[u8], file_len: u64) -> Result<Header, GgufError>
Header { version, alignment, data_start: u64,
         kv: Vec<KvIndex>, tensors: Vec<TensorInfo> }
KvIndex    { key: Range<usize>, type_id: u32, value: Range<usize> }
TensorInfo { name: String, dims: [u64; 4], n_dims: u8,
             type_id: u32, offset: u64, byte_size: u64 }
```

`file_len` is separate from `bytes.len()` because in prefix mode
tensor-data bounds must be checked against the real file, not the
prefix. In whole-file mode they are equal.

Cursor discipline (mirrors `gguf_ref.py`, which is the spec):

- `Cursor { buf: &[u8], pos: usize }`, invariant `pos <= buf.len()`.
  `take(n)` uses `checked_add(pos, n)` + `buf.get(pos..end)`;
  failure is `Err(Truncated{at, need})`, never a panic, never an
  unchecked index. All multi-byte reads go through `take` +
  `from_le_bytes` on a fixed array.
- Counts are sanity-capped against remaining bytes *before* any
  allocation: each KV costs ≥13 encoded bytes, each tensor info
  ≥24, each array element ≥1 (strings ≥8). So
  `count <= remaining / min_size` or reject. This bounds every
  `try_reserve` by input size — a 24-byte file claiming 2^60
  tensors is rejected in O(1) (tested in Python).
- All size arithmetic (`dims` product, byte size, `data_start +
  offset + byte_size`, align-up) in `u64` with `checked_mul/add`;
  overflow → `Err(Overflow)`. `usize` conversion only after a
  `<= file_len` check, via `try_from`.
- Validation, all hard errors: magic, version ∈ {2,3}, duplicate
  KV keys, duplicate tensor names, `n_dims <= 4`, no zero dims,
  `ne[0] % block_elems == 0`, known ggml type id, alignment a
  power of two ≥1 (cap at, say, 4096 — larger is nonsense and
  breaks the arena argument), tensor offset % alignment == 0,
  tensor spans within `file_len`, spans non-overlapping (sort by
  offset, check neighbours; 311 tensors, trivial), BOOL ∈ {0,1},
  strings valid UTF-8 (keys and tensor names eagerly; array string
  elements when decoded), array elem type ≠ ARRAY.
- KV *values* are not decoded during indexing except
  `general.alignment` (needed for `data_start`); its type must be
  UINT32 if present. Everything else decodes on demand through
  typed getters (`get_u32(key)`, `get_f32`, `get_str`,
  `array_len`, `array_str(i)`) that re-run the same bounds checks
  on the indexed span. This keeps the proved surface small: one
  cursor, one walker, getters are thin.

Proof obligations this creates (for the AnTT side, later):
cursor invariant preservation is local; the interesting contract
is the headline one — *if `parse_header` returns Ok, every tensor
span lies within `file_len`, is alignment-aligned, and spans are
pairwise disjoint*, and *the parser terminates on any input*
(loops bounded by pre-capped counts, cursor strictly advances —
each KV/tensor consumes ≥13/24 bytes, which is also the
termination measure). No claim about the *contents* being a valid
Qwen3 — that is a second validation layer (§5) with its own error
type, deliberately separate so format proofs don't depend on
architecture facts.

## 5. Architecture validation layer (after parse, before inference)

Separate `validate_qwen3(header) -> Result<Qwen3Config, _>`:
architecture string, required keys present with expected types,
`block_count` vs actual `blk.N.*` tensor sets complete per layer,
each tensor's dims consistent with config (embd, heads×head_dim,
kv_heads×head_dim, ffn), types in the supported set
{Q4_K, Q6_K, F32, Q8_0?, F16?} per role, tied-embedding rule.
This is where "basic questions" eventually get their weights from;
it is also where a wrong-model file fails loudly instead of
producing garbage logits. Not part of tonight's slice.

## 6. Minimal slice implementable tonight

In order, each step independently checkable:

1. ✅ `gguf_ref.py` reference parser + synthetic-file tests (§7).
   This is the executable spec; Rattle code is a port, and the
   synthetic file is the first test vector for the port.
2. Rattle `gguf` module, parser only: cursor, header, KV index,
   tensor table, validation §4, over `&[u8]`. Unproved build
   first (`--unproved`, like Tier-0 spike), driven by a `main`
   that embeds the synthetic file's header bytes (or reads a path
   from `env::args`) and prints the same summary as
   `gguf_ref.py`'s CLI. Diff the two outputs — that is the test.
3. IO shell: `File::open` + `metadata().len()` + prefix-growth
   `read_exact_at` loop feeding step 2; then arena load of the
   tensor-data section via `mapped::Mapped` + one `read_exact_at`,
   handing `&[u8]` tensor slices to the kernel crate by offset.
4. Typed KV getters + `validate_qwen3` (§5) printing the config.
5. Only then: contracts/proofs for the parser headline property,
   in a proved build on Colab (VM Bazel is blocked; see
   RESULTS-2026-12-26.md). Steps 2-4 must not be presented as
   verified until that verdict exists.

Explicitly out of scope tonight: tokenizer construction from the
arrays, dequantisation, transformer, file-mmap, writing GGUF,
split/sharded GGUF (`general.split.*`), BE files, v1 files.

## 7. Reference implementation status

`gguf_ref.py` (pure stdlib Python): full v2/v3 LE parse, eager
metadata, tensor table with byte sizes and absolute offsets,
overlap/bounds/alignment/duplicate/overflow checks as in §4.
`test_gguf_ref.py` builds a synthetic Qwen3-shaped Q4_K_M file at
`/tmp/synthetic-qwen3-q4km.gguf` (4,789,472 B, 19 KV incl.
tokenizer arrays, 6 tensors Q6_K/Q4_K/F32, alignment 32) and
asserts: metadata values/types round-trip, dims and byte sizes
exact (e.g. `token_embd` Q6_K 430,080 B), offsets 32-aligned,
data round-trip, alignment=16 variant, zero-tensor file, and
rejection of bad magic, v1, absurd KV/tensor counts, and
truncation. **All pass** (run 2026-12-26 22:49 IST).

Known reference-vs-design divergences: eager metadata (design:
lazy index), whole-file bytes only (design: prefix + `file_len`),
alignment not capped at 4096 in Python.

## 8. Blockers / open questions

- **No file mmap in std** (§2-3): read-into-arena is the route;
  upstream std addition is a separate, larger decision.
- **`Vec<T, A>` with `mapped::Mapped`** in the Rattle dialect is
  unverified by me — step 3 may need raw `Allocator::allocate`
  plus manual slice construction, whose proof obligations
  (`bytes_at`, `backing` in `mapped/specs`) need reading first.
- **Proved build still Colab-only** (VM Bazel registry/RAM), so
  parser proofs queue behind the q4k-asm gate; unproved port can
  proceed in parallel without touching that crate.
- Real-file validation needs a real Qwen3 GGUF header to diff
  against (download not authorised tonight); synthetic file
  covers format logic, not converter quirks (e.g. extra KV types,
  `general.quantization_version`, split files).
