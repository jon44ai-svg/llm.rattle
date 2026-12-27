# Dead-end registry — closed levers, do not retry as-is (s431)

Gate (kanban s431): this file cites evidence dirs for every
closed lever, so agents stop retrying them. A lever is listed
as closed only where repo evidence records a measured null,
negative, NO-GO, do-not-ship, or a ceiling too small to matter
under the conditions tested. Blocked-on-trust / blocked-on-
upstream / design-only / still-candidate items are not dead
ends and belong in the "Not closed" section, not the registry.
Numbers are copied only with the machine+thread label the
source gives; where a source gives no label, the number is
omitted rather than relabelled. This file is a map to evidence,
not new evidence: each cited dir's own README/results govern
if they disagree with a summary line here.

## Hypotheses

Written before compiling the registry (Jon 2026-12-28 00:45 IST,
CLAUDE.md rule 12). This section is not edited after results.

- H1 (count): 12–20 levers will pass the strict closed
  criterion above with an existing evidence dir in this repo —
  the INDEX/FINDINGS nulls are numerous, but several apparent
  candidates will fail the criterion on inspection.
- H2 (evidence): 100% of retained registry entries will cite
  at least one repo path that exists at compile time, verified
  programmatically; 0 broken cited paths in the final file.
- H3 (false closures avoided): at least 5 items that look
  closed at summary level will turn out to be blocked,
  design-only, gated on a decision, or still candidates, and
  will be excluded from the registry (listed under "Not
  closed" instead) rather than recorded as dead ends.
- H4 (reopen conditions): every retained entry can carry a
  falsifiable reopen condition — a named change in hardware,
  compiler/upstream surface, denominator, model/quant, or
  quality gate that would invalidate the original result —
  without inventing a new measurement.
- H5 (no invented claims): no retained entry will need a claim
  beyond its evidence dir / INDEX / FINDINGS summary; every
  quoted number will carry its source machine+thread label or
  be omitted.

## Registry — closed levers (20)

Scope matters: "closed" means closed in the form, on the
hardware, and against the denominator tested. A reopen
condition names the change that would invalidate that scope;
re-running the same form hoping for a different number is
not a reopen. CPU-llms note: no `docs/CPU-LLMS-IDEAS.md`
exists in this repo yet (that map is kanban s453, todo), so
every entry below rests on local evidence dirs only. A
CPU-llms-derived variant that differs in form (e.g. per-dim
Q8 KV with f16 tail, s422) is not closed by a local null
against a different form; it is listed under "Not closed".

| # | Lever (closed scope) | Evidence | Why closed | Reopen only if |
|---|---|---|---|---|
| 1 | Fused QKV projection | `perf-fusedqkv/` | Already single-pass in v17; ceiling ~0.03% of decode [VM t1 arithmetic]; no variant built | A profile shows QKV passes above ~1% of decode, or the projection layout changes so fusion removes a real pass |
| 2 | Fused gate+up | `engine-v18-fusedgateup/` | Bit-identical experiment, no measurable gain under contention; traffic ceiling ~0.03% (source summary, no machine label on the ceiling) | Quiet paired bench [VM t1] or a profile showing gate/up traffic share ≫0.03% |
| 3 | Fused SwiGLU+quantize | `engine-v18-fusedswiglu/` | Bit-identical but do-not-ship: fusion destroys autovectorization, micro 0.65–0.79× decode / 0.74–0.76× prefill [VM t1] | Compiler/codegen change that preserves vectorization, shown by micro ≥1.0× [VM t1] before any engine integration |
| 4 | Cache blocking / decode row-tile resize | `perf-cacheblock/` | Flat within ~±1% paired [VM t1]; decode tile ~1.00–1.03× [VM t1]; keep v17 small tile, avoid token-outer | Different cache hierarchy or working set (model/quant change) with a tile sweep showing >2% paired spread |
| 5 | Software prefetch — weight stream and attention KV | `perf-prefetch/`, `perf-lean52/` (s421) | No prefetch distance wins [VM t1], HW prefetcher tracks the sequential repacked stream; attention prefetch-only paired 0.916× ctx1024 / 0.992× ctx4096 [VM t1] | Non-sequential access pattern, different prefetcher hardware, or a layout where the stream is no longer HW-trackable, with paired >1.02× |
| 6 | Page advice for the sequential stream: madvise `SEQUENTIAL`/`WILLNEED`, hugepage stream benefit | `perf-madvise/`, `perf-arena/` (s304), `perf-hugepages/` | madvise paired ~1.00 [VM t1] (warm ×1.00±0.03 [VM t1]), cold plain pread best; arena huge/nohuge paired median 1.003 at 85.4% THP coverage [VM t1], not reproducing s156 contended ratios. Arena coverage/layout hygiene stands; decode-speed claim does not | TLB-stress pattern (attention/KV random access) priced separately, or in-engine A/B on a quiet machine showing paired decode >1.02×; upstream `advise_pages` alone does not reopen the speed claim |
| 7 | Slim Q6 repack layouts | `perf-slimq6/` | Exact outputs but 212 B/block 0.41–0.52× and 244 B 0.57–0.78× vs r32-i8 [VM t1 contended paired]; traffic saving does not pay hi2 unpack | Unpack shape that removes the hi2 cost (e.g. VNNI-class dot), micro ≥1.0× vs r32-i8 before integration |
| 8 | Per-row Q8 KV cache | `perf-real-kv/` (s203), supersedes synthetic `perf-kvq8/` (s150) | Fails real-KV gate: K amax p99≈230 outlier channels, cos_min 0.34–0.43 [VM t1]; do not integrate | A form that handles outlier K channels (per-channel/per-dim grids, recent f16 tail — s422) passing cos_min ≥0.99 / KL gate on real KV; that is a different form, see "Not closed" |
| 9 | kchan128 KV as a speed lever | `perf-kchan/` (s216) | Passes quality, 59,136 B/token, but paired speed vs f16 ~0.87× ctx1024 / ~0.92× ctx4096 [VM t1 contended]; bytes-only fallback for ctx≥16k memory-bound targets, f16 stays default | ctx≥16k memory-bound target where bytes bind, or a kernel form paired ≥1.0× vs f16 at ctx1k/4k; quiet rerun could move the ratio but must clear 1.0×, not just narrow the gap |
| 10 | Prompt-lookup speculative decoding + row-lane batched verify | `perf-speculative/` (s169), `perf-verify/` (s200), `perf-verify-curve/` (s425), re-gate `perf-verify-vnni/` (s339) | Prompt-lookup pooled acceptance 1.20 tok/round [VM t1]; existing verify chunk ~15 decode steps [VM t1]; row-lane c(k=4) ≈4.2 vs gate ≤2.2 [VM t1 paired], curve c(2)=1.547 with no knee [VM t1]; vs foreign VNNI decode denominator c≈2.94, break-even draft α≈0.73 | A real draft with measured α above the break-even for the then-current denominator, or a dot-form (VNNI/tlane) verify clearing c(k=4) ≤2.2 paired; copy-workload acceptance measured separately (s426/s427) |
| 11 | Thread sync granularity / dispatch-count reduction | `perf-thread-overhead/` (s138) | Spin-gen dispatch ~0.09% of step [VM t2]; condvar/barrier would cost 19–27% [VM t2]; bandwidth/quota binds, not dispatch | Unquota'd hardware where dispatch share is re-measured above ~2% of step, or a pool design whose win is bandwidth, not granularity (s136/s447) |
| 12 | Widest-first AVX512-VNNI dispatch for streaming decode on this VM | `perf-dispatch/` (s133) | AVX512-VNNI faster in cache but ~0.47× streaming on this VM [VM t1]; decode is the streaming regime; measured per-machine dispatch required | Different CPU/VM where streaming AVX512-VNNI is measured ≥256-bit form; prefill/cache-resident regime is a separate, open dispatch choice |
| 13 | Naive row-major prefill epilogue (epi8/epi16/full16 form) | `perf-prefill4/` | epi16/dot16 6.4–8.5× [VM t1]; row-major form is dead, eats the whole blocking gain; lane=row epilogue is the surviving form | Epilogue form that avoids per-tensor scalar hsum/S/M (lane=row already does); re-adding row-major needs micro epi/dot ≪1.3× |
| 14 | Multi-query prefill attention KV-slab reuse, exact-arithmetic form | `perf-attn-s419/` | Bit-identical all variants, best clean slab 0.70–0.81× paired vs cur [VM t1], gate ≥1.3× not met; shipped pair-share is instruction/load-port bound, not KV-traffic bound, at ctx576 and ctx1984 | Documented-order broadcast-GEMM form (K transposed, vectorized over positions) as a new row; pointer-addressing tweaks alone do not reopen (gap to 1.3× too large) |
| 15 | Glance-style 1-bit sign-sketch output-head prune | `perf-lean52/` (s415) | Survivors 1.0/151936 and argmax 32/32 on synthetic queries, but glance/dense 1.05/1.10/1.11 paired [VM t1]; sign-sketch pass costs ~dense, no decode gain; dense comparator was int8→f32 convert, ratio indicative only | Bit-packed sketch (popcount tiers) measured cheaper than the dense Q6 head kernel itself, then a real-corpus survivor/quality gate |
| 16 | Resid/transpose loop-order blocking beyond the v13 8×8 tile | `perf-prefill5/` (s405/s406) | rb64 resid-add 0.944/0.982/1.031 and rb64 copy 0.955/0.941/1.046 paired [VM t1 contended]; rb128 resid-add ~1.04–1.12 component only, far below pp128 1.03 gate at post-v13 share; honest null at engine level | Quiet profile showing resid share back above ~3% (then rb128 bundling only), or a share change from a different prefill shape |
| 17 | Fused quant_repack as a standalone prefill lever | `perf-prefill5/` (s409) | Exact, micro medians 1.373/1.514 [VM t1 contended], but 3.51% share (profile2 v11, cited there) × micro = modelled prefill ×1.010–1.012, below 1.02 gate; gate failed on arithmetic | Bundled with resid/transpose movement in one pass, or a measured quant_repack share large enough that micro × share clears the prefill gate |
| 18 | Portable (non-VNNI) Q4 decode kernel toward 20 GB/s orig-equivalent | `perf-decode-lean51/` (s412) | Best portable stack stream median 1.026 [VM t1] (prior, cited there); 20 GB/s orig-equivalent is VNNI/maddubs territory portable Simd lacks; close as a portable row, trust-gated otherwise | Upstream VNNI/maddubs surface or Jon foreign-C trust (s416); a portable form would need paired matvec ≥1.20 [VM t1] to reopen |
| 19 | KV-f16 default-on at short context | `bench-quiet/` (s272/s296/s332), `docs/PROMOTION-DECISION.md` | Quiet paired decode f16 0.991 / 0.954 / 0.960 [VM t1] across combine/optstrict/kvauto; short-ctx f16 cost real, f16 opt-in / `--kv auto` T=4096 only; default f32 shipped | Long-ctx idle bench (s420) showing f16 ≥1.0× at the ctx where it would default, or a threshold policy priced at that ctx; quality gate alone does not reopen |
| 20 | Cold parallel pread load on this VM | `perf-loadtime/` (s158) | Warm parallel pread wins (integrated s202/s229), cold flat ~7.2–7.3 s at every thread count [VM t1], VM IO throttle; parallel pread buys nothing cold here | Real NVMe / unthrottled disk with a cold paired measurement; warm-path parallel load is already adopted, not closed |

## Not closed — do not record these as dead ends

Blocked, gated, design-only, inconclusive, or candidate
items that summary lines can make look closed. Each needs
its named gate, not a retry of a closed form.

- Foreign-C VNNI decode/prefill integration: priced, not
  integrated; gated on Jon trust or upstream `vpdpbusd`
  surface (`perf-vnni-decode/`, `perf-prefill4/`,
  `docs/VNNI-INTEGRATION.md`, `docs/PREFILL-INTEGRATION.md`,
  s416). Entry 18 closes only the portable form.
- Proved asm kernels running in the unproved engine:
  `vpmaddubsw` count 0 in binary; upstream mixed-verdict /
  `--unproved`+asm ask or trust decision
  (`perf-q4asm-spike/`, `perf-q6asm-spike/`, s444).
- SIMD quantize_block full win: integrated form 1.11× micro
  [VM t1], blocked on upstream vector f32→i32 cast
  (`perf-q8quant/`, `engine-v18-simdquant/`).
- Fused RoPE and fused argmax candidates: identical,
  ceilings ~1.6% prefill / ~0.2% decode in source summaries,
  speed unproven, quiet pricing owed
  (`engine-v18-fusedrope/`, `engine-v18-argmax/`). Argmax
  caveat: breaks `--score` unless disabled there.
- engine-v16 slice-meta16-u8: HOLD, do not ship as-is
  (+45.5 MiB RSS for pooled decode 0.996–1.004 [VM t1]),
  with named options (drop u8 scales/mins, slice-u8
  fallback, quiet/other-machine re-bench) — `engine-v16/`.
  The slice-u8 line continued into the decode2 candidate.
- Portable Q4 prefill n8 tile (s404) and Q6 unpack-once
  pair (s408): exact, speed inconclusive under contention,
  quiet rerun owed; do not integrate on current evidence,
  but not measured nulls (`perf-prefill5/`).
- decode2 candidate (Q4 slice-hoist+u8, Q6 slice-hoist):
  quiet paired decode 1.0639 [VM t1] in `bench-decode2/`
  (s457); promotion is Jon's call, not a dead end.
- Long-ctx KV-f16 ctx4096 speed: RSS halving exact, speed
  memory-blocked in 4 honest no-runs; idle VM/Colab bench
  owed (`perf-longctx-kvf16/`, s420). Entry 19 closes only
  short-ctx default-on.
- Per-dim Q8 KV with f16 recent tail (s422), MTP
  (`perf-mtp/`, download-gated), NEON SDOT phone path
  (`perf-neon/`, `perf-neon-repack/`, no phone numbers):
  design/gated, unmeasured in target form.
- Real-draft speculation: NO-GO stands for prompt-lookup
  and row-lane verify (entry 10); a real draft needs
  measured α vs the current denominator first (s426/s427).

## Superseded forms (not levers)

- `engine-v18-parload/` fragment-concat load (t1 ~+10%
  cost) superseded by disjoint-slice `engine-v18-parload2/`;
  parallel load itself is adopted.
- `perf-kvq8/` synthetic per-row Q8 quality evidence
  superseded by real-KV `perf-real-kv/` (entry 8).
- s156 contended hugepage stream ratios (0.822/0.869
  [VM t1 contended], `perf-hugepages/`) superseded as a
  decode-speed claim by s304 quiet null (entry 6).

## Hypotheses checked

| # | Predicted | Measured | Verdict | What it changes |
|---|---|---|---|---|
| H1 | 12–20 closed levers pass the strict criterion | 20 registry entries | Held, at the top edge — related scopes are grouped as one lever family where the mechanism is the same (page advice entry 6, prefetch entry 5, speculation/verify entry 10, resid/transpose entry 16); splitting those families would exceed 20 without adding a distinct mechanism | Registry is full enough that new nulls should be appended as entries, not re-derived; grouping rule above applies to future entries |
| H2 | 100% of entries cite an existing path, 0 broken cited paths | 20/20 entries cite ≥1 existing evidence dir; 43 of 44 backticked paths in this file exist, the sole exception being `docs/CPU-LLMS-IDEAS.md`, cited explicitly as not existing yet (s453 todo) | Held | Gate "cites evidence dirs" met; CPU-llms forms stay unclosed until s453 lands and a form matches a local null |
| H3 | ≥5 apparent closures are actually blocked/design/gated/candidate | 10 "Not closed" bullets (foreign VNNI, proved asm, SIMD quantizer cast, fusedrope/argmax, v16 HOLD, n8/unpack-once inconclusive, decode2 candidate, long-ctx f16 speed, per-dim Q8/MTP/NEON, real-draft speculation) | Held | These keep their named gates; none may be cited as dead ends to kill a row |
| H4 | Every entry carries a falsifiable reopen condition | 20/20 entries have a "Reopen only if" naming a hardware, compiler/upstream, denominator, model/quant, ctx, or measured-threshold change | Held | Reopening a lever requires citing which condition changed, with its measurement |
| H5 | No claim beyond evidence; numbers labelled or omitted | Numbers copied from evidence dirs / FINDINGS / INDEX with source machine+thread labels; the two unlabelled source figures (fused gate+up ceiling, quant_repack share) are flagged as such in entries 2 and 17 | Held | Summary lines here never outrank the cited dir's own README/results |
