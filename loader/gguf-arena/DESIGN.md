# GGUF weight access / arena — probe results + plan (2026-12-26 overnight)

Slice: how a Rattle program gets Q4_K/Q6_K weight bytes from a GGUF
file into kernel-ready memory. Builds on the parser
(`../gguf-rattle/gguf_parse.rt`, validated `Header`/`TensorInfo`) and
the loader design (`../gguf/DESIGN.md` §2–3: no file mmap, prefix-read
+ arena). This slice **ran** the APIs instead of only grepping them.
Unproved local build only; no model downloaded; synthetic files only.

Files: `probe.rt` (API probes + tensor directory + block extraction +
f16→f32), `gen_synthetic.py` (8,384 B synthetic GGUF + independent
expected output), `check.py` (diff + assert), `make_big.py` (sparse
417,600,128 B synthetic for RSS), `build.sh` (unproved, adds
`mapped`+`arena` crates — both need only `core`).

Result: `check.py` — **22 canonical lines exact vs Python, 15 probe
lines, 0 `ok=false`**. Build ~2.4 s (cached stdlib).

## 1. API facts (grep + run-verified)

Paths relative to `~/workspace/openrattle-01736db1/rattle/library/`.
All of these worked from an unconfined `main` in the probe:

| Facility | Evidence | Probe |
|---|---|---|
| `std::fs::read(path) -> io::Result<Vec<u8>>` whole file | `std/src/fs.rt:53` | `fs_read ok` |
| `File::open`, `metadata() -> Metadata::len()/is_file()` | `std/src/fs/file.rt:58,98`; `std/src/fs/status.rt:140,152` | `metadata ok` |
| `Read::read` chunked (7 B buffer, 1198 chunks), `read_exact`, `read_to_end`, `read_vectored` (`IoSliceMut::new`), `Read::take(n)` | `std/src/io/read.rt:17,27,31,37,53,71,81`; impl `std/src/fs/file.rt:216-254`; `std/src/io/vectored.rt:86` | all `ok` |
| `Seek::seek(Start/Current/End)`, `stream_position`, `rewind` | `std/src/io/seek.rt:17-57`; impl `std/src/fs/file.rt:297-301` | `seek_read_exact ok` |
| `FileExt::read_at/read_exact_at` (pread64, position untouched; EOF = `Err`, not short read) via `std::os::unix::fs::FileExt` | trait+impl `std/src/fs/file/offsets.rt:12-83`; re-export `std/src/os/unix.rt:50` | `read_at ok pos_after=0`, `read_exact_at_eof ok` |
| `Vec<T, A: Allocator>` generic; `Vec::with_capacity_in(cap, alloc)`, `new_in`, `resize`, `try_reserve[_exact]` | `alloc/src/vec.rt:45,143,149`; `alloc/src/vec/editing.rt:56,290`; `alloc/src/vec/growing.rt:25` | used throughout |
| `mapped::Mapped` allocator: anonymous zeroed pages, unmap on free, align > 4096 refused | `mapped/src/lib.rt:16-42`, `mapped/README.md`; `core::operations::{map_pages,unmap_pages}` `core/src/operations.rt` (intrinsics) | §2 |
| `arena::Arena::new_in(size, parent)`, allocate via `&*arena`, `reset()` | `arena/src/lib.rt:34-48`, `arena/README.md` | §2 |
| `f32::from_bits/to_bits`, `u16/u32/u64::from_le_bytes` | `core/src/num/floats.rt:192,199`; `core/src/num/bits.rt:73` | used |
| **File mmap: does not exist** (re-confirmed: no `mmap` in std/core; `map_pages` is anonymous only, no fd) | grep 2026-12-26 | — |
| **f16 type/conversion: does not exist** (no `f16` in core/alloc/std) | grep 2026-12-26 | §4 |

Caveats unchanged from `../gguf/DESIGN.md` §2: `File` ghost IO claim
(plain `Read`/`FileExt` fine unconfined; claimed programs go through
`fs::logged`), IO boundary is `#[partial]`, parser stays total.

## 2. Arena findings (the load-bearing part)

`Vec<u8, Mapped>` **works as the weight arena, no raw allocator code
needed** — this resolves the open question in `../gguf/DESIGN.md` §8:

```rattle
let mut arena: Vec<u8, Mapped> = Vec::with_capacity_in(data_len, Mapped);
arena.resize(data_len, 0);
file.read_exact_at(&mut arena[..], data_start as u64)?;
```

Measured on the synthetic: `ptr % 4096 == 0`, `ptr % 32 == 0`, and
the Q4_K block slice pointer `% 32 == 0` (arena base page-aligned +
tensor offsets 32-aligned in-file ⇒ every 144 B/210 B block
32-aligned — aligned ymm loads for the maddubs kernel). Capacity ==
requested length exactly (no growth slack). Drop unmaps, returning
pages to the OS immediately.

`Arena<Mapped>` also works (`Arena::new_in(n, Mapped)`, then
`Vec::with_capacity_in(n, &*arena)`), and its cut happened to be
4096-aligned here — but that is arithmetic luck (arena size minus cut
size), not a guarantee: `Arena::new_in` requests align 1 from the
parent (`arena/src/lib.rt:35`, align 1) and `Bump::allocate` cuts from the
top honouring only the element alignment (1 for `u8`). For one big
weight block, plain `Vec<u8, Mapped>` is simpler and alignment-true
by construction. `Arena` earns its keep later for many small
scratch/KV allocations with `reset()`, not for weights.

Plain `Vec<u8>` (Global) also happened to be 32-aligned at this size
(large allocations land on fresh pages in practice) — **not** a
contract; do not rely on it. `Mapped` is the guarantee.

One API trap found by running: tensor **names live in the header
bytes**, weights may live in the arena image. `find_tensor` must take
header bytes, `tensor_bytes`/`q4k_block` take `(header, image,
image_base)` where `image_base` is 0 for whole-file and `data_start`
for the arena. First probe version conflated them and panicked on
the arena lookup; fixed and covered by `mapped_vec ok` (block bytes
from arena == block bytes from whole file).

## 3. Tensor directory

Over parsed header + in-memory image (`probe.rt`, minimal walker;
production reuses `gguf_parse.rt`'s `Header` — same fields):

- `find_tensor(header, dir, name) -> Option<&Tensor>` — linear scan,
  ~311 tensors in a real 0.6B, trivial; build a name→index map only
  if profiling ever asks.
- `tensor_bytes(image, base, dir, t) -> Option<&[u8]>` — bounds via
  `slice.get`, span pre-validated against `file_len` at parse time
  (prefix mode: `file_len` ≠ `bytes.len()`, spans checked against
  the real file — probe `prefix_growth ok final_prefix=1024`).
- `q4k_block(header, image, base, dir, name, block) -> Option<&[u8;144]>`
  — type-checked (Q6_K tensor returns `None`), OOB block `None`.
  Verified vs Python: tensor offsets/sizes/FNV-1a64, Q4_K block 0/5
  `d`/`dmin` f32 bits, 12 scale bytes, qs checksum, head hex; Q6_K
  block 0 `d` at byte 208 + 16 scale bytes. All exact.

Block layouts (ggml): Q4_K 144 B = `d` f16, `dmin` f16,
`scales[12]`, `qs[128]`; Q6_K 210 B = `ql[128]`, `qh[64]`,
`scales[16]` (i8), `d` f16. Kernels receive `&[u8]` tensor slices
(or block slices) + dims; no dequantised copy is materialised.

## 4. f16 scales

No f16 in core, so `probe.rt` carries a bit-exact `f16_to_f32(u16)
-> f32` (sign/exponent rebias, subnormal normalisation loop, inf/NaN
passthrough). Verified against Python `struct 'e'` on 13 vectors
incl. ±0, subnormal min `0x0001`→`0x33800000`, `0x03ff`/`0x0400`
boundary, max `0x7bff`, ±inf, NaN — all exact.

Handling plan: convert `d`/`dmin` **per block, on the fly in the
kernel prologue** (2 conversions per 256 elems — noise), keep weights
in native GGUF layout. Do not pre-convert a side table: for 0.6B
(~2.7M Q4_K/Q6_K blocks) an f32 pair table is ~22 MB and a second
thing to keep in sync, for zero measured need. If the proved kernel
wants it, the conversion is a small total function — but note the
subnormal loop needs a termination measure (≤10 iterations); a
branchless integer form exists if proofs prefer it. Scales proper
(Q4_K `scales[12]` packed 6-bit, Q6_K i8) are integers — unpack in
kernel, no float involved.

## 5. Memory: whole-file vs prefix+arena (measured)

Synthetic 417,600,128 B file (≈ Qwen3-0.6B Q4_K_M size class;
real file ~0.4 GB), sparse zeros, this VM. `--arena-only` mode =
production shape: 1 MiB prefix (grows ×2; real header with tokenizer
arrays is several MB, expect 2–3 growths), parse, one
`read_exact_at` of the data section into `Vec<u8, Mapped>`, FNV over
the tensor to force touching every page.

Measured in §5.1; the arithmetic:

| Strategy | Peak weight RAM | Notes |
|---|---|---|
| Whole-file `fs::read`, keep it, kernels slice it | ~400 MB | Simplest; base alignment **not** guaranteed (Global Vec) |
| Whole-file + copy into arena, drop file | ~800 MB transient | Pointless duplication |
| **Prefix + arena (chosen)** | **~400 MB + few-MB prefix** | Page-aligned base, one copy, header names retained in prefix |

Viability: Colab 12 GB and phone 12 GB both fit any row for 0.6B;
the difference matters at 1.7B (~1.1 GB file: 2.2 GB transient for
copy strategy, still fits, but on the phone it competes with
Termux/Android and the KV cache) and for load time (one pread of
the data section vs read+memcpy). Prefix+arena is ~15 lines over
whole-file and is the design; whole-file remains the fallback for
tiny/test files. No mmap means RAM-resident weights (not
page-cache-shared) and a full read at startup — accepted in
`../gguf/DESIGN.md` §3; revisit only on measured load-time/RAM pain.

### 5.1 Measured (sparse synthetic, this VM)

- `--arena-only`: **1.12 s wall, 399 MiB peak RSS** (child
  `ru_maxrss`) for a 417,600,000 B arena + 1 MiB prefix, FNV touching
  every page. Peak ≈ arena size, no hidden second copy. (Sparse
  zero file: measures alloc+pread+touch, not disk throughput; a real
  file adds storage read time, page-cache permitting.)
- The full probe (whole-file + chunked copy + arena + arena cut +
  plain Vec, ≥5 live copies ≈ 2 GB) on the same file **aborted
  (rc −4) after ~151 s** on this memory-tight VM, peak child RSS
  797 MiB at abort — cause not isolated (allocator abort under
  pressure is the likely shape), but it is direct evidence that
  multi-copy strategies are the ones that die first. Not used as a
  clean whole-file measurement; whole-file single-copy RSS was not
  separately measured.

## 6. Exact production plan (next slice)

1. Merge directory accessors into the parser crate: `Header` from
   `gguf_parse.rt` + `find_tensor`/`tensor_bytes`/`q4k_block`
   signatures from §3 (header bytes retained alongside arena).
2. IO shell: `File::open` → `metadata().len()` → prefix growth
   (1 MiB ×2, `read_exact_at`) → `parse_header(prefix, file_len)` →
   `Vec<u8, Mapped>` arena + one `read_exact_at(data_start)` →
   hand `&[u8]` slices to kernels by name. `--arena-only` in
   `probe.rt` is this shell minus `validate_qwen3`.
3. `f16_to_f32` moves with the Q4_K/Q6_K kernels; per-block on the
   fly (§4).
4. Proofs later, Colab: parser headline property first
   (`../gguf/DESIGN.md` §4); arena/`Mapped` already carries specs
   (`mapped/specs`), `Vec<T, Mapped>` needs no new trusted code.

## 7. Blockers / open

- **No file mmap, no f16** in std/core (§1) — both worked around,
  neither blocks Tier-0/1. Upstream additions are separate decisions.
- Real-file validation still needs a real Qwen3 GGUF (not authorised
  tonight): converter quirks, actual header size/prefix growths,
  actual `data_start`, tied-embedding absence — synthetic covers
  format logic only.
- Proved build is Colab-only (VM Bazel blocked); everything here is
  unproved and must not be presented as verified.
- `read_exact_at` of ~400 MB in one call: fine here; if a future
  host caps pread size, chunk it (loop already exists inside
  `read_exact_at`, `offsets.rt:22-40`).
