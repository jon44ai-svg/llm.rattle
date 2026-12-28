# loader-mmap-zerocopy-s652 — s652 mmap zero-copy [VM t1]

Wave2-F, branch quill/session-load, base origin/main a06513e.
Candidate only, disjoint dir, no promotion/downloads/notebooks.
s530 priced mmap and said NO-GO upstream (Open Rattle std has
no fd-backed mapping; rechecked 2026-12-28: library std/os/
mapped grep = no mmap/MappedFile) with a hard gate before any
R1 build: quiet-VM rerun of its micro (H5 stream2 x1.31
measured under loadavg ~15, inconclusive; H2/H3 absolutes).
s652 is that gate plus the zero-copy loader shape itself:
micro.c parses the GGUF header + tensor table over a PROT_READ
mapping (pointers into mapping, zero data-section copy),
audits per-tensor 32-alignment of zero-copy pointers, and
pairs against arena arms (shipped orig-drop shape +/- the
zero-fill s530 indicted). Engine integration remains blocked
upstream (named, not faked in C); this is the candidate +
gate evidence for Jon/upstream decision.

Arms (one process each, taskset -c 3 [VM t1], warm cache,
5 rounds rotated, paired ratios): zerocopy_lazy (map+parse,
touch header page only), zerocopy_touch (map+parse+stream
checksum data section), zerocopy_populate (MADV_POPULATE_READ
data range + stream), arena_pread (anon arena, pread data,
no zero-fill), arena_zero (memset 0 + pread = shipped
orig-drop load shape). Per sample: t_ready (tensor table
usable), t_load, t_stream2, t_drop, checksum, table hash,
tensor/type counts, misaligned32, RSS/HWM/Pss/Private/Shared,
minflt, rss_after.

## Hypotheses

Written before any s652 build/run (rule 12). Loadavg at
writing ~1.6 (quiet vs s530 ~15); paired ratios headline,
absolutes quotable only with loadavg.

- H1 identity [VM t1]: checksum identical across
  zerocopy_touch/populate + arena arms; table_hash, tensor
  count, type counts, data_start identical all 5 arms
  (predict q4k=168, q6k=29 per engine weights line,
  data_start=5,952,192, alignment=32);
  lazy checksum differs by construction.
- H2 lazy ready [VM t1]: zerocopy_lazy t_ready median
  < 0.020 s and RSS < 30,000 KiB, paired t_ready lazy/
  arena_pread < 0.05. Why: map+parse touches header pages
  only (~6 MB header, tensor table in first pages); arena
  is usable only after the full 391 MB copy. This is the
  zero-copy start-latency buy R1/R2 both get.
- H3 stream2 quiet gate (s530 H5) [VM t1]: paired
  t_stream2 zerocopy_touch/arena_pread median 0.92-1.08.
  Why: s157 warm-stream null x1.00+-0.03; s530 x1.31 was
  sibling RAM pressure evicting file pages. If >1.08 again
  quiet, file-backed re-stream is really slower and R1
  orig-mmap prefill gives back part of orig-drop's +12% pp
  edge — R1 stays NO-GO on perf, not just upstream cost.
- H4 populate [VM t1]: paired t_load populate/touch median
  0.4-0.9 (s530: 0.4686 contended). Populate faults data
  range in bulk before the stream.
- H5 zero-fill, quiet [VM t1]: paired t_load arena_pread/
  arena_zero median 0.3-0.9 — zero-fill tax persists quiet
  but smaller than s530's 0.089 under thrash. If ~1.0,
  s530 H3 was contention-only and option A (kill zero-fill)
  loses its urgency.
- H6 RSS shape [VM t1]: after load RSS touch ~= arena
  (0.85-1.10x, HWM not lowered — s530 H4), Private touch
  << arena (predict touch < 100,000 KiB vs arena
  > 350,000 KiB sole-mapper accounting permitting),
  rss_after within 15,000 KiB of baseline all arms.
- H7 alignment [VM t1]: misaligned32 = 0 all arms (data
  base 32-aligned: mapping page base + data_start%32=0;
  tensor offsets 32-aligned in file). Any nonzero = kernel
  alignment regression in zero-copy pointers, named.

Gate: R1 revisit evidence iff H1,H2,H7 hold and H3 in band.
Even then upstream intrinsic+spec is Jon/upstream call.

## Hypotheses checked (`run.log`, `results.json`) [VM t1]

Loadavg 1m ~5.2 throughout (NOT quiet — siblings; paired
ratios + identity/RSS are the conclusions, absolutes
steal-affected). Medians: lazy t_ready 0.0117 s RSS 6,928 KiB;
touch t_load 0.2192 t_stream2 0.0610 RSS 388,556; populate
t_load 0.2121; arena_pread t_load 0.9124 t_stream2 0.0487;
arena_zero t_load 2.1047. minflt: mmap arms ~6,178, arena
~97,580, lazy 214.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | one checksum/table, q4k168 q6k29 data_start 5952192 | sum `daee9768eea90532` (= s530) 20/20 full arms, table_hash `27f068804ffb2851` all arms, tensors=310 kv=32 alignment=32 | **held** |
| H2 | lazy t_ready <0.020 s, RSS <30k, paired <0.05 | 0.0117 s, 6,928 KiB, paired **0.0062** | **held**: tensor table usable ~160x sooner than arena copy, at 7 MB RSS |
| H3 | stream2 touch/arena_pread 0.92-1.08 quiet | paired **1.0949**, rounds 0.82-1.31, loadavg 5.2 not quiet | **failed as stated / inconclusive**: much smaller than s530 x1.31 at loadavg ~15, still above band; quiet gate NOT discharged |
| H4 | populate/touch t_load 0.4-0.9 | paired **0.8554** | **held** (edge; s530 0.4686 contended) |
| H5 | arena_pread/arena_zero 0.3-0.9 | paired **0.4603** | **held**: zero-fill tax persists at loadavg 5; killing it (s530 option A) still the cheapest load win |
| H6 | RSS touch~=arena, Private touch << arena, rss_after baseline | RSS ratio 1.014; Private touch 387,020 vs arena 381,716 KiB; rss_after ~1.6k all | RSS/drop **held**, Private bound **failed**: sole-mapper Private_Clean accounting (as s530 rounds 4-5); Pss touch 387,133 vs arena 381,846 — no Pss win while sole mapper at this load |
| H7 | misaligned32 = 0 | 0 all 25 samples | **held**: zero-copy tensor pointers 32-aligned |

Gate: H1/H2/H7 held, H3 not in band and not quiet — R1
revisit evidence **not** met; s530 NO-GO stands. What is new:
zero-copy GGUF view parses/validates (310 tensors, table hash,
alignment audit) with t_ready 12 ms / RSS 7 MB [VM t1]
contended, i.e. lazy start is real if upstream ever adds
fd-mmap; engine integration remains blocked upstream, and
the stream2 quiet rerun is still owed before any R1 build.
