# Thread pool design: persistent workers, row partitioning (s136, 2026-12-27)

Design only. No engine source is changed by s136 and nothing is
built or benched on this machine (repo-only: no Rattle compiler,
no model). Every number below is quoted from the repo write-up
named beside it and keeps its machine+thread label; no new
measurement is claimed.

Port target is the current promotion lineage
(`engine-v19-full-combine-strict` / `engine-v19-kvauto`), because
the only matvec pool in the repo (`archive/engine-threaded2/`) is based on
`archive/engine-v12/`, and the v19 engines' only threads are the
`--load-threads` weight-load path. The false-sharing side of the
same buffers is audited separately in
[FALSE-SHARING-AUDIT.md](FALSE-SHARING-AUDIT.md) (s140).

## Evidence the design is built on

- `archive/perf-threads/README.md` — Rattle std has `std::thread::spawn` /
  `spawn_with_stack` / `scope`, `park` / `unpark`,
  `available_parallelism`, `Atomic*`, `core::hint::spin_loop`,
  `Mutex`, and a futex `Barrier`. There is no thread pool and no
  spin barrier in std, so the pool is engine-local. Spawn-per-matvec
  is dead on arrival (~10-50 us/launch on normal Linux, ms under the
  VM scheduler).
- `archive/engine-threaded2/README.md` + s137 — the working reference:
  persistent pool over `engine-v12`, static row-group / row-tile
  partition, bit-identical `gen_sha 6f9867799d6f` at t1/t2/t4
  (`check.py` PASS), interleaved pp128gen128: t2 paired prefill
  +23-25% / decode +4-15% vs t1; t4 decode 0.74-0.79x is the VM's
  ~1.5-CPU shared-quota artifact, not a design verdict.
- `archive/perf-thread-overhead/README.md` (s138) — empty-dispatch cost,
  median of 7 order-rotated rounds: spin-generation 0.144 us
  [VM t2] vs condvar 31.8/40.2 us, barrier 45.5/36.2 us, spawn
  30.0/27.1 us. At 197 matvec dispatches/step (7 x 28 layers +
  logits) that is ~28 us/step (0.09% of the 33.333 ms normed step
  [VM t1]) with spin-gen, vs ~6.3 ms (19%) condvar / ~9.0 ms (27%)
  barrier. Per-matvec dispatch is kept; granularity is not the
  lever.
- `archive/profile2/` (quoted in perf-thread-overhead): decode is 85.93%
  matvec, 14.07% attention+rest (attention 10.39% at ctx ~191 and
  growing with ctx). `archive/bench-fair5/`: prefill matmat is the bigger
  gap (52.8% of ggml prefill, 75.1% decode [VM t1]), so prefill
  matmat tiles are part of the same pool.
- `archive/perf-thread-overhead/` Amdahl ceiling: step(s) = 33.333 *
  (0.141 + 0.859/s) + n*sync, base 30 tok/s normed [VM t1]:
  s=1.32 -> 37.9 tok/s (1.26x), s=1.5 -> 42.0 (1.40x), s=2.0 ->
  52.5 (1.75x) at n=197 spin dispatch. It is the model the port
  benchmark is checked against, not a promise.

## Design

### 1. One-thread fast path (default unchanged)

`--threads 1` stays today's engine, bit-identical by construction:
with `threads <= 1` no workers are spawned and every dispatch wrapper
takes the existing serial branch (threaded2 builds the Pool struct
with n=1 and `pool_run` returns after the serial `pool_exec`; no
atomics touched, no threads). Default stays threads=1 on the
candidate; flip to default N is Jon's call after the gates below.

### 2. Pool lifecycle

- Spawn N-1 workers once after weight load/repack, before the timed
  token loop (one `std::thread::spawn` per worker, Arc<Pool> shared).
  Main is worker 0 and computes chunk 0 itself; there is no extra
  main thread.
- Registration: each worker pushes `thread::current()` into
  `Mutex<Vec<Thread>>` at start; main yields until all N-1 registered,
  so no dispatch `unpark` can be missed.
- Shutdown after the token loop: `shutdown = 1`, bump generation,
  unpark every worker, join every handle (no detached threads).
- Default worker stacks (Rattle std 2 MiB per perf-threads) fit the
  scratch in section 6 (<= 32 KiB per frame); no custom stack size.

### 3. Job descriptor and memory order

One `Arc<Pool>` holds every atomic. Main stores the job descriptor
fields (Relaxed) and then `generation = g + 1` (SeqCst); workers spin
on `generation` (Acquire) and only then read the descriptor. Main
waits for `done == N-1` (Acquire) before returning, so the raw
pointers (weights, acts, out) stay valid for the whole job; the next
dispatch overwrites the descriptor only after that wait. Pointers are
usize fields; the buffers they name stay alive because main blocks in
`pool_run` until every worker has finished.

Both park paths are SeqCst Dekker pairs on both sides:

- dispatch vs park: main `generation.store(SeqCst)` /
  `parked.load(SeqCst)`; worker `parked.fetch_add(1, SeqCst)` /
  `generation.load(SeqCst)` before `park()`.
- done vs main-park: worker `done.fetch_add(1, SeqCst)` /
  `main_parked.load(SeqCst)`; main `main_parked.store(1, SeqCst)` /
  `done.load(SeqCst)` before `park()`.

Release/Acquire alone reorders into a missed unpark and deadlocks —
`engine-threaded` saw it live; keep SeqCst on all four edges.

### 4. Work units and row partitioning (v19 call sites)

Every job kind is a pure row partition of an existing kernel: the
range form `*_range(u0, u1)` is the original loop with changed bounds
and, for prefill kernels, zeroing only its own out slice. Per-row
accumulation order is unchanged, so output is bit-identical at any
thread count. Units and the v19 wrapper each kind hooks:

| kind | v19 wrapper / kernel | unit | unit count | out element |
|---|---|---|---|---|
| 0 | decode Q4_K rep `matvec_nib64_q4` | 64-row group | rows/64 | y[r] (4 B) |
| 1 | decode Q6_K rep `matvec_r32_q6` | 32-row group | rows/32 | y[r] (4 B) |
| 2 | decode orig/fallback `matvec_q` row loop | 16 rows | rows/16 | y[r] (4 B) |
| 3 | prefill Q4_K `matmat_n4_q4` (`matmat_q`) | 4-row tile | rows/4 | out[r*T+t] |
| 4 | prefill Q4_K `matmat_tlane_q4` (rows%4!=0) | 1 row | rows | out[r*T+t] |
| 5 | prefill Q6_K `matmat_n8_q6` (rows%8==0) | 8-row tile | rows/8 | out[r*T+t] |
| 6 | prefill Q6_K `matmat_tlane_q6` | 1 row | rows | out[r*T+t] |
| 7 | prefill rep `matmat_rep_q4` | 64-row group | rows/64 | out[r*T+t] |
| 8 | prefill rep `matmat_rep_q6_n8` / `matmat_rep_q6` | 32-row group | rows/32 | out[r*T+t] |
| 9 | decode greedy logits `argmax_r32_q6` | 32-row group | rows/32 | (val, idx) slot |

Hook points in `archive/engine-v19-full-combine-strict/engine.rt` (kvauto's
base; shapes verified on the model with h=1024, q=2048, kv=1024,
ffn=3072, vocab=151936, 28 layers, d=128, nkv=8):

- `matvec_q_rep` is the single decode dispatch point: rep_kind 1 ->
  kind 0 over `store.q4[w.rep_idx]`; rep_kind 2 -> kind 1 over
  `store.q6[w.rep_idx]`; else kind 2 over `matvec_q`'s row loop with
  `fb_slice(fb, w)`. `matvec_rep` quantizes the input serially and
  calls the same point. Callers: wq/wk/wv/wgate/wup and non-fused
  logits via `matvec_q_rep`; wo/wdown via `matvec_rep`. The input
  quantize (`quantize_input` / `rmsnorm_quant_fused`) stays serial.
- `matmat_any` is the single prefill dispatch point: arena branch
  `matmat_q` (kinds 3/4/5/6 by the type_id/rows conditions inside
  `matmat_q`), rep_kind 1 -> kind 7, rep_kind 2 -> kind 8
  (`matmat_rep_q6_n8` when r==32 && rows%32==0 && t_count%32==0,
  else `matmat_rep_q6`), fallback `matmat_q`. Note v19's `matmat_q`
  has an n8 Q6 branch that threaded2 (v12-based) did not have.
- `argmax_r32_q6` (greedy, `temp <= 0 && !debug && !score &&
  rep_kind==2`) is kind 9: each worker runs the exact per-lane
  `bv/bi` fold plus the 16-lane final reduce over its 32-row group
  range and stores `(best_val, best_idx)` into its own padded slot
  (init `(-1000000.0, 0)`, same as the kernel). Main reduces slots in
  ascending worker order with the same rule as the kernel's lane
  reduce: `v > best_val || (v == best_val && idx < best)`. Ties stay
  smallest-index, so greedy ids are unchanged. N==1 keeps the existing
  function verbatim. `argmax_masked_simd` (non-fused path) and
  `sample_token` / `select_topk_masked` stay serial; the logits
  matvec in the non-fused path is already kind 1/2.
- Stays serial (Amdahl 14.07% in decode): attention
  (`attn_decode_*`, `attn_prefill_simd*`), `qk_norm_rope_kv` (KV
  writes), `transpose_rt`, `rmsnorm_into`, `quantize_input`,
  `quantize_repack`, `resid_add_rt`, `embed_any`, sampler,
  checksum/print.

### 5. Dispatch, spin and thresholds

- Static equal chunks: `chunk = ceil(units / N)`; worker i takes
  `[i*chunk, min((i+1)*chunk, units))`, main chunk 0. Units are
  homogeneous row groups/tiles (perf-cacheblock s139: row tiles flat
  +-1% [VM t1]); a dynamic work-stealing queue would add a contended
  atomic fetch per unit for no measured imbalance.
- Spin-then-park on both sides: workers spin `spin` iterations
  (default 1000) on `generation` (covers back-to-back Q->K->V and
  gate->up), then mark parked (Dekker) and `thread::park()`. Main
  spins on `done`, then marks main_parked and parks; the last worker
  unparks main. Parking across attention/argmax gaps keeps the pool
  from burning the VM's shared CPU quota and phone battery.
- `min_bytes` gate: serial in main when work_bytes < min_bytes
  (default 1,500,000 B, the value archive/bench-fair4 ran with). work_bytes =
  weight bytes for decode, weight bytes x t_count for prefill. On
  Qwen3-0.6B the smallest decode matvecs are wk/wv ~50 us each at t1
  (perf-thread-overhead: 1.47/1.40 ms / 28); `units < 2` also forces
  serial.
- Stats line split decode (kind <= 2) vs prefill: par/ser calls,
  bytes, wall, GB/s, dispatch/wait us per call (threaded2 format), so
  a slow run can be attributed to sync vs work.

### 6. Per-worker scratch

All existing scratch is declared inside the kernel body and is
therefore one copy per call stack, i.e. per worker once the body is
split: `wu_all` `[[i16; 64]; 256]` 32 KiB (`matmat_rep_q4`),
`wc_all` `[[i16; 32]; 256]` 16 KiB (`matmat_rep_q6`, `_n8`), `wu` /
`wc` 256-512 B, `s_arr` / `m_arr` / `t_arr`. Two exceptions are heap
allocations inside prefill kernels and must not stay on the parallel
path: `matmat_tlane_q4` allocates `vec![0i32; t_count]` twice and
`matmat_tlane_q6` once per call. At 196 prefill matmats/chunk and N
workers that is 400-800 malloc/free pairs per chunk against the
global allocator. `--chunk` is restricted to {32, 64, 128}
(`t_count <= 128`), so port rule: replace those `vec!` with stack
`[i32; 128]` (assert t_count <= 128) — same arithmetic, no heap
traffic. No scratch is shared between workers (see s140 FS-6).

### 7. Alignment prerequisite (s140)

Out buffers must be 64 B aligned before dispatch. Group boundaries
are 64 B multiples (64-row Q4 = 256 B, 32-row Q6 = 128 B, prefill
row stride t_count x 4 B >= 128 B), so with a 64 B-aligned base every
partition boundary is cache-line aligned and no output line is
written by two workers. Today `vec![0.0f32; ...]` guarantees 4 B
alignment only (allocator 16 B); add a small aligned-alloc helper
(over-allocate by 16 f32, slice at the first 64 B boundary) for
output buffers and KV when the pool lands — details and arithmetic
in [FALSE-SHARING-AUDIT.md](FALSE-SHARING-AUDIT.md) FS-4/FS-8.

### 8. CLI, banner, isolation

- `--threads N` (default 1), `--spin N` (default 1000), `--min-bytes N`
  (default 1500000), parsed beside `--load-threads`. They are
  independent: load threads are scoped `thread::scope` threads that
  fill disjoint rep group ranges at load and exit before compute;
  the pool is compute-only.
- Banner appends `threads=N spin=S min_bytes=B` after the existing
  fields so `gates`' banner-prefix parsers keep working.
- No change to shipped `engine-v17`; the port is a new anchored
  candidate dir (below).

## Port plan (VM; not started here)

1. New candidate `archive/engine-v19-kvauto-threaded/` with `transform.py`
   anchored on `../engine-v19-kvauto/engine.rt` (same sibling +
   anchor pattern as kvauto <- shapepolicy). The `engine-v19` prefix
   is auto-discovered by `tools/check_transforms.py` (it mirrors
   sibling `engine-*` dirs into the temp tree); an `engine-v20-*`
   name would need that tool's prefix list extended. Derive from
   kvauto (latest candidate, built in CI unproved job) so the pool
   stacks on the shapepolicy + strict + guards base, not on s255.
2. Apply anchor-asserted substitutions exactly once each (as in
   `archive/engine-threaded2/transform.py`): range forms for the kernels in
   section 4, Pool + `pool_new` / `pool_run` / `pool_exec` /
   `pool_worker` / `pool_start` / `pool_shutdown`, wrapper hooks in
   `matvec_q_rep` / `matmat_any` / `argmax_r32_q6`, aligned
   out/KV allocation (section 7), tlane `vec!` -> stack arrays
   (section 6), `--threads/--spin/--min-bytes` parsing + banner.
   Pool field layout uses cache-padded `#[repr(C, align(64))]` per
   s140 FS-1/FS-2, not threaded2's `[u64; 7]` fields.
3. Keep the N==1 path the original serial code/loops; range forms
   with `u0=0, u1=units` are verbatim under full bounds (threaded2's
   precedent) but the 1-thread gate below is what proves it.
4. Gates before default-on:
   - Exactness: pp128/gen128 `gen_sha` pins f32 `6f9867799d6f` and
     f16 `4a9dee8c4031` at threads 1/2/4, both `--kv f32` and
     `--kv f16` (plus `--kv auto` stays equal to the f32 pin below
     T=4096); QA 30-prompt gen-id agreement vs v17 (bench-qa s223);
     `--score` byte-identical both modes (316/316 lines f32, ppl
     23.2243 / 21.9530); guards 13/13 and strict probes unchanged;
     `check.py`-style full stripped-log diff t1/t2/t4 vs the kvauto
     base (gen ids, text, top5, checksum, gen_sha); argmax kind 9
     over 512 greedy tokens 0 id diffs vs N==1.
   - Build: unproved `-O3` pinned compiler, simplify notes <= 1
     (today's one known f16-attn note; watch for new scalar-epilogue
     refuse notes from the range rewrites, perf-next class).
     `tools/check_transforms.py` green (regenerates engine.rt
     byte-identically).
   - Speed gate: the port's own candidate README gets the following
     as a `## Hypotheses` block **before** its first bench run
     (rule 12), and the candidate row is not done until its
     `## Hypotheses checked` is filled in. This task ran no bench.

| # | hypothesis | label | prediction | pass line | why |
|---|---|---|---|---|---|
| H1 | decode paired t2/t1 | [VM t2] | 1.15-1.30x | >= 1.10x | threaded2 1.31x vs v12 t1; Amdahl s=1.32 -> 1.26x |
| H2 | prefill pp128 paired t2/t1 | [VM t2] | 1.20-1.30x | >= 1.15x | threaded2 +23-25% paired |
| H3 | decode t1 vs serial base | [VM t1] | 1.00 +- 2% | A/A spread | 1-thread fast path, no pool work |
| H4 | sync share of step | [VM t2] | <= 0.5% | <= 1% | 197 x 0.144 us = 28 us vs 33.3 ms |
| H5 | t4 vs t2 scaling | unquota'd 3450U 4C/8T | t4 >= t2 | not a VM gate | VM ~1.5-CPU quota; VM t4 0.74-0.79x is artifact |
| H6 | kind 9 argmax | any | 0 id diffs | 0 diffs | same strict >, smallest-index reduce |

## Non-goals

Attention/KV parallelism (the next lever after the pool: attention
already 10.39% of decode at ctx ~191 and growing; s148/s151 kernels
are the input), NUMA/core pinning (phone pinning is s180), dynamic
work stealing, a Rattle upstream pool ask (std already has atomics,
park/unpark, threads), changing the default thread count or promoting
anything (Jon's call), speculative verify (closed, s339).

## Files

- `docs/THREADPOOL-DESIGN.md` — this doc.
- `docs/FALSE-SHARING-AUDIT.md` — s140 buffer/layout audit.
- `tools/check_threadpool_audit.py` — static drift gate: pool and
  v19 kernel/buffer needles, line-boundary arithmetic, INDEX links.
  Proposed CI python-job step (coordinator owns `.github`):
  `python3 tools/check_threadpool_audit.py`
