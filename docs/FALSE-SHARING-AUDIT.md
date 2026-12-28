# False-sharing audit: activation + KV buffers (s140, 2026-12-27)

Static audit, repo-only machine: no Rattle compiler and no model
here, so nothing in this doc is a measured speed number. Every
offset, stride and line count below is exact integer arithmetic on
the committed source (`archive/engine-threaded2/engine.rt` for the pool +
kernels, `archive/engine-v19-full-combine-strict/engine.rt` for the current
promotion-lineage buffers), pinned by `tools/check_threadpool_audit.py`.
Cache line assumed 64 B (x86-64 VM/desktop and the Dimensity 7050
ARM cores all use 64 B lines).

Scope: the buffers a worker pool would write or share — pool control
atomics, decode/prefill activation outputs, per-worker scratch, the
KV cache, and the `--load-threads` repack fill — for the design in
[THREADPOOL-DESIGN.md](THREADPOOL-DESIGN.md). "Today" = the engine
as it exists: only `engine-threaded2` runs a matvec pool; v19 has the
scoped load threads only. Concurrency today is stated per finding.

## Summary

| ID | Object | Concurrent today | Verdict | Cost (exact arithmetic) | Fix |
|---|---|---|---|---|---|
| FS-1 | `Pool` pad fields under `repr(Rust)` | n/a (layout) | latent spec gap | none now | `#[repr(C, align(64))]` |
| FS-2 | `parked` / `main_parked` / `shutdown` / descriptor lines | park path + every dispatch | line shared, minor | ~1 line handoff per park-transition dispatch | one cache line per group |
| FS-3 | `done` completion counter | every dispatch, all workers | true sharing (RMW) | 1 RMW/worker/dispatch; ~0.1 us each | watch at t4; slotted flags if measured |
| FS-4 | decode out `Vec<f32>`s | every dispatch (pool) | boundary line if base misaligned | <= 1 line/boundary/dispatch (2 at t4) | 64 B-align out buffers; kind-2 chunk % 16 rows |
| FS-5 | prefill `out_c` | every matmat (pool) | same as FS-4 | same | same alignment helper |
| FS-6 | per-worker stack scratch | pool | none (private) | 0 | stack; tlane `vec!` -> stack arrays |
| FS-7 | weights, `ActsT`, acts, rope, mask | pool | none (read-only) | 0 | clean |
| FS-8 | KV caches f32 / f16 | serial today | misaligned base only | +12.5% (f32) / +25% (f16) write line touches if base%64 != 0 | 64 B-align caches; future partitions then line-safe |
| FS-9 | `--load-threads` repack fill | load only | boundary line if base misaligned | 1 line/boundary/tensor over seconds | shared alignment helper; keep Q4 parities in one thread |
| FS-10 | pool mutexes vs stats line | unpark path | negligible | ~0 (stats read at end) | pad under FS-2 |

## FS-1 Pool padding is not a layout guarantee

`archive/engine-threaded2/engine.rt` `struct Pool` declares, in source order:
`n`, `min_bytes`, `spin` (usize, 8 B each), `generation: AtomicU64`,
`_pad1: [u64; 7]`, `done: AtomicU64`, `_pad2: [u64; 7]`,
`shutdown`, `parked`, `main_parked`, then the descriptor and stats.
Source-order byte offsets (all fields 8 B aligned):

| offset | field(s) |
|---:|---|
| 0..24 | `n`, `min_bytes`, `spin` |
| 24..32 | `generation` |
| 32..88 | `_pad1` (56 B) |
| 88..96 | `done` |
| 96..152 | `_pad2` (56 B) |
| 152..176 | `shutdown`, `parked`, `main_parked` |
| 176..264 | descriptor: `kind` .. `chunk` (11 usize atomics) |
| 264.. | `threads`, `main_thread` Mutexes, then the 16 `d_*`/`p_*` stats |

`done - generation = 64` exactly, so `generation` and `done` are
always in different cache lines regardless of base alignment (any
two addresses 64 B apart differ in line number by one). The pad
reads 56 B not 64 B because the fields before it are 24 B: with a
64 B-aligned base, `generation` is at 24..32 (line 0) and `done`
at 88..96 (line 1). **But `Pool` is `repr(Rust)`** (no `#[repr(...)]`
in the file): field order is not a language guarantee, only a
current-compiler behaviour, so the separation rests on an
unspecified property. `Arc<Pool>` also allocates only to
`align_of::<Pool>() = 8`; host allocation is typically 16 B, never
64 B.

Fix: `#[repr(C, align(64))]` on `Pool`, or wrap each hot atomic
group in `#[repr(align(64))] struct CachePadded<T>(T)`. `Arc`
honours an over-aligned target alignment. No output/speed change
expected; it makes the layout a contract.

## FS-2 Control atomics sharing lines with each other and the descriptor

Who touches what (from `pool_run`, `pool_worker`, `pool_start`,
`pool_shutdown`):

| field | main | workers |
|---|---|---|
| `generation` | store SeqCst once/dispatch (and on shutdown); read before bump | load Acquire in spin loop; load SeqCst in Dekker recheck |
| `done` | store 0 Relaxed before bump; load Acquire spin; load SeqCst Dekker | `fetch_add(1, SeqCst)` once/job |
| `parked` | load SeqCst every dispatch | `fetch_add(1)` / `fetch_add(u64::MAX)` on park path |
| `main_parked` | store 1/0 SeqCst on park path | load SeqCst after `done++` by last worker |
| `shutdown` | store 1 once | load Acquire once/job |
| descriptor | store 11 fields Relaxed before bump | load Acquire after new generation |
| `threads` / `main_thread` Mutexes | lock on unpark path (when `parked > 0`) | lock `threads` at start; last worker locks `main_thread` on main-parked path |
| `d_*` / `p_*` stats | `fetch_add` Relaxed every dispatch | never |

Line grouping with base % 64 = 0: line 2 = `shutdown`, `parked`,
`main_parked`, `kind`, `w_ptr` (last two are descriptor); line 3 =
`w_len` .. `units`; line 4 = `chunk` + Mutexes. With base % 64 = 16
(typical): line 2 = `shutdown`, `parked`, `main_parked`; line 3 =
descriptor `kind` .. `t_count`; line 4 = `type_id`, `units`, `chunk`,
Mutexes.

Consequence: on the base-aligned layout the descriptor's first two
fields share a line with `main_parked`. Main's `main_parked.store(1)`
on the park path invalidates that line while workers may still be
reading `kind`/`w_ptr` at job start; a worker's `parked` RMW between
dispatches invalidates it for main's next descriptor store (an RFO).
Steady-state spin dispatches touch none of `parked` / `main_parked`
(workers spin in the loop without marking parked until `spin`
exhausts), so this is one line handoff per **park-transition**
dispatch, not per matvec — sub-microsecond-scale. `shutdown`'s read
once per job sits on the parked line: read-shared, no invalidations.
Stats are main-only and never share with an RMW writer except the
`main_thread` Mutex lock by the last worker on the main-parked path
(stats are read at the end; cost ~0).

Fix (with FS-1): one cache line each for `generation`; `done`;
`parked` + `main_parked`; the descriptor block; the Mutexes; the
stats block.

## FS-3 `done` is a contended RMW counter

Every worker does `done.fetch_add(1, SeqCst)` on one line at job
end, and main spins `done.load(Acquire)` on the same line. k
workers => k serialized exclusive-line transfers per dispatch, plus
main's `done.store(0)` before the bump (handoff main -> workers ->
main once per dispatch).

Measured reference (perf-thread-overhead, median of 7 rotated
rounds): spin-gen dispatch 0.144 us [VM t2] (k=1), run2 1.27 us /
[VM t4] 2.54 us with mins 0.099 / 0.214 us — the run2/t4 medians
are quota artifacts (spinning steals the shared 1.5-CPU quota). At
~0.1 us per contended line transfer, k=3 (t4) adds ~0.2-0.3 us per
dispatch => 197 x 0.3 us ~= 60 us/step ~= 0.18% of the 33.3 ms
normed step [VM t1]. Small against decode work, but it is the sync
term that grows with thread count.

Options: per-worker completion slots (`done[i]` each on its own
padded line, main polls until all N-1 are set and resets), or keep
the counter for N<=3 and measure t4 on unquota'd hardware before
changing (rule 12). Any replacement must keep the release/acquire
edge: a worker's `done` update is what publishes its output rows to
main, and main's wait is what publishes the next descriptor to
workers.

## FS-4 Decode activation outputs: boundary lines and base alignment

v19 decode calls `matvec_q_rep` / `matvec_rep` writing into
`Vec<f32>` activations allocated once in `main` (Qwen3-0.6B shapes:
`h` 1024, `q` 2048, `k`/`v` 1024, `attn` 2048, `proj` 1024, `gate`/
`up`/`act` 3072, `logits` 151936). Every output element is one f32
(`y[r]`); 16 elements = 64 B.

Work units are 64-row groups for Q4_K nib64 (256 B = 4 lines) and
32-row groups for Q6_K r32 (128 B = 2 lines). **Unit sizes are
multiples of 64 B**, so partition boundaries `i*chunk` are line
boundaries *relative to the base*. What is not guaranteed is the
base: `Vec<f32>` guarantees 4 B alignment, the host allocator
returns 16 B; 64 B is not guaranteed. With base % 64 = 16 (say),
group 0 occupies bytes 16..272: the line at 256..320 holds group 0's
last 16 B and group 1's first 48 B.

So: if base is 64 B aligned, **zero** false sharing (each worker's
lines are private). If base % 64 != 0, **one false-shared line per
worker boundary per dispatch** (both workers write that line: worker
i's last few rows, worker i+1's first rows). At t4 (3 workers, 2
boundaries, 197 dispatches/step) that is at most 394 boundary-line
pairs per step; bound with ~0.05-0.2 us per bounce when workers
finish together: 20-80 us/step ~= 0.06-0.24% of 33.3 ms. Usually
less — main runs chunk 0 and finishes at a different time from the
last worker.

Kind 2 (orig/fallback `matvec_q` row loop) is the exception that
must be handled explicitly: a row is 4 B, so a line spans 16 rows.
`matvec_rows_range` splits by row; if `chunk` is not a multiple of
16, the boundary line is split between two workers even with an
aligned base. Logits `rows = 151936` happens to give
`ceil(151936/4) = 37984 = 16 x 2374` at t4, but arbitrary vocab
shapes do not. The design (THREADPOOL-DESIGN section 4) uses
16-row units for kind 2 so chunk is always whole units.

Fix: 64 B-align activation outputs at allocation (helper:
over-allocate `len + 16` f32, slice at the first 64 B boundary);
then every group/tile boundary in FS-4 and FS-5 is line-aligned.

## FS-5 Prefill `out_c`

`out_c` is `Vec<f32>` `max_rows * chunk_t` (Qwen3-0.6B: 3072 x 128 x
4 B = 1.5 MiB). Layout is `out[row * t_count + t]` with
`t_count in {32, 64, 128}` (`--chunk 32|64|128`), so a row is
`t_count * 4` B = 128 / 256 / 512 B — all multiples of 64 B. Units:
n4 tile = 4 rows (512 / 1024 / 2048 B), n8 tile = 8 rows (1024 /
2048 / 4096 B), tlane row = 1 row (128..512 B), rep groups = 32 or
64 rows (4096..32768 B). Every unit and every boundary is a multiple
of 64 B from the base, and the range kernels' zeroing loop stops at
`r1 * t_count`, i.e. exactly at the boundary. Same single caveat as
FS-4: base alignment only; the same alignment helper removes it.
`transpose_rt` / `resid_add_rt` run serially in main after the
dispatch barrier; no concurrency there.

## FS-6 Per-worker scratch is private (and tlane `vec!` is not scratch-shaped)

Kernel scratch is stack-local inside each kernel body
(`wu_all` `[[i16; 64]; 256]` 32 KiB in `matmat_rep_q4`; `wc_all`
`[[i16; 32]; 256]` 16 KiB in `matmat_rep_q6`/`_n8`; `wu`, `wc`,
`s_arr`, `m_arr`, `t_arr` small). Each worker thread has its own
stack (separate mapping; spawn default 2 MiB per perf-threads), so
two workers' scratch never shares a line. No fix needed; keep
scratch as locals or per-worker structs, never in `Pool`.

Two prefill kernels allocate with `vec!` per call:
`matmat_tlane_q4` (`s_arr = vec![0i32; t_count]`,
`m_arr = vec![0i32; t_count]`) and `matmat_tlane_q6`
(`t_arr = vec![0i32; t_count]`). This is not false sharing, but it
is the only per-dispatch heap traffic on the parallel path: 196
prefill matmats/chunk x up to 2 allocs x N workers = ~400-800
malloc/free pairs per chunk against the global allocator. `--chunk`
caps `t_count` at 128, so replace them with stack `[i32; 128]`
(assert) — same arithmetic, zero allocator involvement.

## FS-7 Read-only shared inputs are clean

Weights (`rep.u`/`scales`/`mins`/`d`/`dmin`/`c`, fallback `fb`
copies, arena slice), `ActsT` (`qs`, `bsums`, `d`), `acts: [Q8K]`,
`rope_cos`/`rope_sin`, `mask`, `mask_bias`, `bias` are all read-only
during a dispatch, so every worker's line is in Shared state and no
invalidations occur. The serial stages before dispatch read/write
these in main; the `generation` SeqCst store -> Acquire load is the
publish edge, and main waits for `done == N-1` before touching them
again (workers never retain pointers past `pool_exec`). Note
`orig-drop` drops the arena after the first prefill (`arena_vec =
None`): the pool's first prefill job still reads the arena as
read-only, which is fine. No finding.

## FS-8 KV cache: layout is line-safe, base alignment is not guaranteed

Allocation in v19 `main`: `kcache32`/`vcache32` `Vec<f32>` or
`kcache16`/`vcache16` `Vec<u16>`, each `layers * nkv * cap * d`
elements (only the selected pair non-empty). Layout
`[L][NKV][cap][D]`:

- position slice: `d * elem` = **512 B f32 / 256 B f16** at d=128;
- head slice: `cap * d * elem` = `512 * cap` B f32 (any cap gives a
  multiple of 64 B), `256 * cap` B f16;
- layer slice: `nkv * cap * d * elem` = `4096 * cap` B f32,
  `2048 * cap` B f16 — multiples of 64 B.

So like the outputs, **every boundary is a multiple of 64 B from the
base**; the base is `Vec<f32>` (4 B guaranteed, 16 B allocator) or
`Vec<u16>` (2 B guaranteed) — 64 B is not guaranteed. Two facts
follow:

1. **Today (serial KV writes):** no false sharing exists. Decode runs
   `qk_norm_rope_kv` per layer in main; prefill runs the token loop
   `t = 0..n` serially in main; attention reads are serial too. The
   only effect of a misaligned base is line arithmetic: a 512 B
   position vector at base % 64 = 16 spans **9 lines instead of 8**
   and a 256 B f16 vector spans **5 instead of 4**. Per decode token
   there are 2 K/V x 28 layers x 8 heads = **448 vectors** (K and V
   each 114,688 B/token = 1,792 lines aligned; together 229,376 B =
   3,584 lines, matching the banner's `kv_bytes_token=229376`). One
   extra line per vector = 448 x 64 = 28,672 B of extra line touches
   per token = **+12.5% f32 / +25% f16** on KV write lines. Against
   the ~390 MB weight stream per decode token that is ~0.007% — far
   below any measurable threshold, so no speed claim is made either
   way; the serial `qk_norm_rope_kv` writes each vector contiguously,
   so the extra partial lines mostly merge in the store buffer.
2. **Future parallel KV writes / attention (THREADPOOL-DESIGN
   non-goal, next lever):** partitions will be per head (head slice
   512*cap B) or per position (512/256 B). With a 64 B-aligned base
   every boundary is line-aligned and there is no false sharing; with
   today's unaligned base every boundary line is split between two
   workers (1 shared line per boundary per write). f16 writes are
   scalar 2 B stores into `Vec<u16>`; whole-position partitions keep
   each line in one worker, so no word-tearing / RMW issue.

Fix: allocate both KV caches 64 B aligned (same helper as FS-4; the
f32 cache is 224 KiB/token at cap, the extra 16 f32 + pad is
nothing). Free to do; required before any parallel KV/attention
work; not a speed claim today.

## FS-9 `--load-threads` repack fill: disjoint groups, base alignment only

The v19 load path (`thread::scope`, static `group_range`) fills
disjoint group ranges of the repack vectors. Per-group byte sizes:

| vector | Q4_K (group = 64 rows) | Q6_K (group = 32 rows) |
|---|---|---|
| u / c | `blocks * 256 * 32` = 8192*blocks B | 8192*blocks B |
| scales / mins | `blocks * 8 * 64` = 512*blocks B | `blocks * 16 * 32` = 512*blocks B |
| d / dmin | `blocks * 64 * 4` = 256*blocks B | `blocks * 32 * 4` = 128*blocks B |

All multiples of 64 B => boundaries are line-aligned from the base
(same base-alignment caveat: `Vec<u8>` guarantees 1 B, `Vec<f32>`
4 B). With ~310 tensors and seconds-long load, one possible shared
boundary line per repack vector per boundary is negligible; no
action beyond sharing the alignment helper when the pool lands.

No intra-group RMW race today: `fill_q4_groups` writes `u_out[idx] =
u` for the low nibble (`parity == 0`) and `u_out[idx] |= u << 4` for
the high nibble (`parity == 1`), and both parities are local rows of
the **same** group loop in the same thread. If a future change splits
a group's rows across threads, that `|=` becomes a cross-thread
read-modify-write on shared bytes (a data race, not just false
sharing) — keep the parity pairs in one worker. The per-thread read
buffer `data = vec![0u8; group_bytes]` is private. `reads`
(`read_exact_at`) touch no shared output lines.

## FS-10 Pool mutexes vs stats line

`threads` and `main_thread` Mutexes are declared immediately before
the 16 stat atomics, so the `main_thread` Mutex's line can share
with the first stats fields. `main_thread` is locked by at most one
worker, only on the main-parked completion path; stats are main-only
`fetch_add`s and only printed at the end. Cost ~0; pad the Mutex
block separately under FS-2 rather than tracking it.

## Hypotheses for the VM A/B when the fix lands (rule 12; not run)

Pre-register these in the experiment write-up before running; they
are predictions, not results:

- **H1 — output/KV 64 B alignment:** on unquota'd t4 hardware, paired
  decode ratio (aligned vs plain `vec!`) changes by <= 0.5% and is
  likely inside A/A noise; the fix is a prerequisite for parallel
  KV/attention, not a speed win. Pass line: no regression outside A/A
  spread; exactness unchanged.
- **H2 — KV write line touches at long ctx:** [VM t1] ctx >= 2048,
  decode tok/s difference is below noise (arithmetic: 28,672 B/token
  vs ~390 MB weights ~= 0.007%). If a run shows > 0.5% it is
  contention/window drift, not KV alignment.
- **H3 — `done` slotted flags:** [t4 unquota'd] dispatch median falls
  ~0.2-0.3 us vs the shared counter; only pursue if the pool's t4
  dispatch/wait stats (threaded2 stats line) show wait shares >
  ~0.5% of step. Keep the counter otherwise (simpler, one release
  point).
- **H4 — `repr(C, align(64))` Pool:** zero output change, no speed
  expectation.

## Files

- `docs/FALSE-SHARING-AUDIT.md` — this audit.
- `docs/THREADPOOL-DESIGN.md` — s136 pool design that consumes it.
- `tools/check_threadpool_audit.py` — static gate pinning the pool
  field order/padding, kernel and allocation needles, and the line
  arithmetic above (stdlib only; proposed CI python-job step:
  `python3 tools/check_threadpool_audit.py`).
