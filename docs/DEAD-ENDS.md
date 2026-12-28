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
| 1 | Fused QKV projection | `archive/perf-fusedqkv/` | Already single-pass in v17; ceiling ~0.03% of decode [VM t1 arithmetic]; no variant built | A profile shows QKV passes above ~1% of decode, or the projection layout changes so fusion removes a real pass |
| 2 | Fused gate+up | `archive/engine-v18-fusedgateup/` | Bit-identical experiment, no measurable gain under contention; traffic ceiling ~0.03% (source summary, no machine label on the ceiling) | Quiet paired bench [VM t1] or a profile showing gate/up traffic share ≫0.03% |
| 3 | Fused SwiGLU+quantize | `archive/engine-v18-fusedswiglu/` | Bit-identical but do-not-ship: fusion destroys autovectorization, micro 0.65–0.79× decode / 0.74–0.76× prefill [VM t1] | Compiler/codegen change that preserves vectorization, shown by micro ≥1.0× [VM t1] before any engine integration |
| 4 | Cache blocking / decode row-tile resize | `archive/perf-cacheblock/` | Flat within ~±1% paired [VM t1]; decode tile ~1.00–1.03× [VM t1]; keep v17 small tile, avoid token-outer | Different cache hierarchy or working set (model/quant change) with a tile sweep showing >2% paired spread |
| 5 | Software prefetch — weight stream and attention KV | `archive/perf-prefetch/`, `archive/perf-lean52/` (s421) | No prefetch distance wins [VM t1], HW prefetcher tracks the sequential repacked stream; attention prefetch-only paired 0.916× ctx1024 / 0.992× ctx4096 [VM t1] | Non-sequential access pattern, different prefetcher hardware, or a layout where the stream is no longer HW-trackable, with paired >1.02× |
| 6 | Page advice for the sequential stream: madvise `SEQUENTIAL`/`WILLNEED`, hugepage stream benefit | `archive/perf-madvise/`, `archive/perf-arena/` (s304), `archive/perf-hugepages/` | madvise paired ~1.00 [VM t1] (warm ×1.00±0.03 [VM t1]), cold plain pread best; arena huge/nohuge paired median 1.003 at 85.4% THP coverage [VM t1], not reproducing s156 contended ratios. Arena coverage/layout hygiene stands; decode-speed claim does not | TLB-stress pattern (attention/KV random access) priced separately, or in-engine A/B on a quiet machine showing paired decode >1.02×; upstream `advise_pages` alone does not reopen the speed claim |
| 7 | Slim Q6 repack layouts | `archive/perf-slimq6/` | Exact outputs but 212 B/block 0.41–0.52× and 244 B 0.57–0.78× vs r32-i8 [VM t1 contended paired]; traffic saving does not pay hi2 unpack | Unpack shape that removes the hi2 cost (e.g. VNNI-class dot), micro ≥1.0× vs r32-i8 before integration |
| 8 | Per-row Q8 KV cache | `archive/perf-real-kv/` (s203), supersedes synthetic `archive/perf-kvq8/` (s150) | Fails real-KV gate: K amax p99≈230 outlier channels, cos_min 0.34–0.43 [VM t1]; do not integrate | A form that handles outlier K channels (per-channel/per-dim grids, recent f16 tail — s422) passing cos_min ≥0.99 / KL gate on real KV; that is a different form, see "Not closed" |
| 9 | kchan128 KV as a speed lever | `archive/perf-kchan/` (s216) | Passes quality, 59,136 B/token, but paired speed vs f16 ~0.87× ctx1024 / ~0.92× ctx4096 [VM t1 contended]; bytes-only fallback for ctx≥16k memory-bound targets, f16 stays default | ctx≥16k memory-bound target where bytes bind, or a kernel form paired ≥1.0× vs f16 at ctx1k/4k; quiet rerun could move the ratio but must clear 1.0×, not just narrow the gap |
| 10 | Prompt-lookup speculative decoding + row-lane batched verify | `archive/perf-speculative/` (s169), `archive/perf-verify/` (s200), `archive/perf-verify-curve/` (s425), re-gate `archive/perf-verify-vnni/` (s339) | Prompt-lookup pooled acceptance 1.20 tok/round [VM t1]; existing verify chunk ~15 decode steps [VM t1]; row-lane c(k=4) ≈4.2 vs gate ≤2.2 [VM t1 paired], curve c(2)=1.547 with no knee [VM t1]; vs foreign VNNI decode denominator c≈2.94, break-even draft α≈0.73 | A real draft with measured α above the break-even for the then-current denominator, or a dot-form (VNNI/tlane) verify clearing c(k=4) ≤2.2 paired; copy-workload acceptance measured separately (s426/s427) |
| 11 | Thread sync granularity / dispatch-count reduction | `archive/perf-thread-overhead/` (s138) | Spin-gen dispatch ~0.09% of step [VM t2]; condvar/barrier would cost 19–27% [VM t2]; bandwidth/quota binds, not dispatch | Unquota'd hardware where dispatch share is re-measured above ~2% of step, or a pool design whose win is bandwidth, not granularity (s136/s447) |
| 12 | Widest-first AVX512-VNNI dispatch for streaming decode on this VM | `archive/perf-dispatch/` (s133) | AVX512-VNNI faster in cache but ~0.47× streaming on this VM [VM t1]; decode is the streaming regime; measured per-machine dispatch required | Different CPU/VM where streaming AVX512-VNNI is measured ≥256-bit form; prefill/cache-resident regime is a separate, open dispatch choice |
| 13 | Naive row-major prefill epilogue (epi8/epi16/full16 form) | `archive/perf-prefill4/` | epi16/dot16 6.4–8.5× [VM t1]; row-major form is dead, eats the whole blocking gain; lane=row epilogue is the surviving form | Epilogue form that avoids per-tensor scalar hsum/S/M (lane=row already does); re-adding row-major needs micro epi/dot ≪1.3× |
| 14 | Multi-query prefill attention KV-slab reuse, exact-arithmetic form | `archive/perf-attn-s419/` | Bit-identical all variants, best clean slab 0.70–0.81× paired vs cur [VM t1], gate ≥1.3× not met; shipped pair-share is instruction/load-port bound, not KV-traffic bound, at ctx576 and ctx1984 | Documented-order broadcast-GEMM form (K transposed, vectorized over positions) as a new row; pointer-addressing tweaks alone do not reopen (gap to 1.3× too large) |
| 15 | Glance-style 1-bit sign-sketch output-head prune | `archive/perf-lean52/` (s415) | Survivors 1.0/151936 and argmax 32/32 on synthetic queries, but glance/dense 1.05/1.10/1.11 paired [VM t1]; sign-sketch pass costs ~dense, no decode gain; dense comparator was int8→f32 convert, ratio indicative only | Bit-packed sketch (popcount tiers) measured cheaper than the dense Q6 head kernel itself, then a real-corpus survivor/quality gate |
| 16 | Resid/transpose loop-order blocking beyond the v13 8×8 tile | `archive/perf-prefill5/` (s405/s406) | rb64 resid-add 0.944/0.982/1.031 and rb64 copy 0.955/0.941/1.046 paired [VM t1 contended]; rb128 resid-add ~1.04–1.12 component only, far below pp128 1.03 gate at post-v13 share; honest null at engine level | Quiet profile showing resid share back above ~3% (then rb128 bundling only), or a share change from a different prefill shape |
| 17 | Fused quant_repack as a standalone prefill lever | `archive/perf-prefill5/` (s409) | Exact, micro medians 1.373/1.514 [VM t1 contended], but 3.51% share (profile2 v11, cited there) × micro = modelled prefill ×1.010–1.012, below 1.02 gate; gate failed on arithmetic | Bundled with resid/transpose movement in one pass, or a measured quant_repack share large enough that micro × share clears the prefill gate |
| 18 | Portable (non-VNNI) Q4 decode kernel toward 20 GB/s orig-equivalent | `archive/perf-decode-lean51/` (s412) | Best portable stack stream median 1.026 [VM t1] (prior, cited there); 20 GB/s orig-equivalent is VNNI/maddubs territory portable Simd lacks; close as a portable row, trust-gated otherwise | Upstream VNNI/maddubs surface or Jon foreign-C trust (s416); a portable form would need paired matvec ≥1.20 [VM t1] to reopen |
| 19 | KV-f16 default-on at short context | `archive/bench-quiet/` (s272/s296/s332), `docs/archive/PROMOTION-DECISION.md` | Quiet paired decode f16 0.991 / 0.954 / 0.960 [VM t1] across combine/optstrict/kvauto; short-ctx f16 cost real, f16 opt-in / `--kv auto` T=4096 only; default f32 shipped | Long-ctx idle bench (s420) showing f16 ≥1.0× at the ctx where it would default, or a threshold policy priced at that ctx; quality gate alone does not reopen |
| 20 | Cold parallel pread load on this VM | `archive/perf-loadtime/` (s158) | Warm parallel pread wins (integrated s202/s229), cold flat ~7.2–7.3 s at every thread count [VM t1], VM IO throttle; parallel pread buys nothing cold here | Real NVMe / unthrottled disk with a cold paired measurement; warm-path parallel load is already adopted, not closed |

## Not closed — do not record these as dead ends

Blocked, gated, design-only, inconclusive, or candidate
items that summary lines can make look closed. Each needs
its named gate, not a retry of a closed form.

- Foreign-C VNNI decode/prefill integration: priced, not
  integrated; gated on Jon trust or upstream `vpdpbusd`
  surface (`perf-vnni-decode/`, `archive/perf-prefill4/`,
  `docs/VNNI-INTEGRATION.md`, `docs/PREFILL-INTEGRATION.md`,
  s416). Entry 18 closes only the portable form.
- Proved asm kernels running in the unproved engine:
  `vpmaddubsw` count 0 in binary; upstream mixed-verdict /
  `--unproved`+asm ask or trust decision
  (`archive/perf-q4asm-spike/`, `archive/perf-q6asm-spike/`, s444).
- SIMD quantize_block full win: integrated form 1.11× micro
  [VM t1], blocked on upstream vector f32→i32 cast
  (`archive/perf-q8quant/`, `archive/engine-v18-simdquant/`).
- Fused RoPE and fused argmax candidates: identical,
  ceilings ~1.6% prefill / ~0.2% decode in source summaries,
  speed unproven, quiet pricing owed
  (`archive/engine-v18-fusedrope/`, `archive/engine-v18-argmax/`). Argmax
  caveat: breaks `--score` unless disabled there.
- engine-v16 slice-meta16-u8: HOLD, do not ship as-is
  (+45.5 MiB RSS for pooled decode 0.996–1.004 [VM t1]),
  with named options (drop u8 scales/mins, slice-u8
  fallback, quiet/other-machine re-bench) — `archive/engine-v16/`.
  The slice-u8 line continued into the decode2 candidate.
- Portable Q4 prefill n8 tile (s404) and Q6 unpack-once
  pair (s408): exact, speed inconclusive under contention,
  quiet rerun owed; do not integrate on current evidence,
  but not measured nulls (`archive/perf-prefill5/`).
- decode2 candidate (Q4 slice-hoist+u8, Q6 slice-hoist):
  quiet paired decode 1.0639 [VM t1] in `archive/bench-decode2/`
  (s457); promotion is Jon's call, not a dead end.
- Long-ctx KV-f16 ctx4096 speed: RSS halving exact, speed
  memory-blocked in 4 honest no-runs; idle VM/Colab bench
  owed (`archive/perf-longctx-kvf16/`, s420). Entry 19 closes only
  short-ctx default-on.
- Per-dim Q8 KV with f16 recent tail (s422), MTP
  (`archive/perf-mtp/`, download-gated), NEON SDOT phone path
  (`archive/perf-neon/`, `archive/perf-neon-repack/`, no phone numbers):
  design/gated, unmeasured in target form.
- Real-draft speculation: NO-GO stands for prompt-lookup
  and row-lane verify (entry 10); a real draft needs
  measured α vs the current denominator first (s426/s427).

## Superseded forms (not levers)

- `archive/engine-v18-parload/` fragment-concat load (t1 ~+10%
  cost) superseded by disjoint-slice `archive/engine-v18-parload2/`;
  parallel load itself is adopted.
- `archive/perf-kvq8/` synthetic per-row Q8 quality evidence
  superseded by real-KV `archive/perf-real-kv/` (entry 8).
- s156 contended hugepage stream ratios (0.822/0.869
  [VM t1 contended], `archive/perf-hugepages/`) superseded as a
  decode-speed claim by s304 quiet null (entry 6).

## Hypotheses checked

| # | Predicted | Measured | Verdict | What it changes |
|---|---|---|---|---|
| H1 | 12–20 closed levers pass the strict criterion | 20 registry entries | Held, at the top edge — related scopes are grouped as one lever family where the mechanism is the same (page advice entry 6, prefetch entry 5, speculation/verify entry 10, resid/transpose entry 16); splitting those families would exceed 20 without adding a distinct mechanism | Registry is full enough that new nulls should be appended as entries, not re-derived; grouping rule above applies to future entries |
| H2 | 100% of entries cite an existing path, 0 broken cited paths | 20/20 entries cite ≥1 existing evidence dir; 43 of 44 backticked paths in this file exist, the sole exception being `docs/CPU-LLMS-IDEAS.md`, cited explicitly as not existing yet (s453 todo) | Held | Gate "cites evidence dirs" met; CPU-llms forms stay unclosed until s453 lands and a form matches a local null |
| H3 | ≥5 apparent closures are actually blocked/design/gated/candidate | 10 "Not closed" bullets (foreign VNNI, proved asm, SIMD quantizer cast, fusedrope/argmax, v16 HOLD, n8/unpack-once inconclusive, decode2 candidate, long-ctx f16 speed, per-dim Q8/MTP/NEON, real-draft speculation) | Held | These keep their named gates; none may be cited as dead ends to kill a row |
| H4 | Every entry carries a falsifiable reopen condition | 20/20 entries have a "Reopen only if" naming a hardware, compiler/upstream, denominator, model/quant, ctx, or measured-threshold change | Held | Reopening a lever requires citing which condition changed, with its measurement |
| H5 | No claim beyond evidence; numbers labelled or omitted | Numbers copied from evidence dirs / FINDINGS / INDEX with source machine+thread labels; the two unlabelled source figures (fused gate+up ceiling, quant_repack share) are flagged as such in entries 2 and 17 | Held | Summary lines here never outrank the cited dir's own README/results |

## Update s546 — dead-ends wave (2026-12-28 overnight)

Scope: rows/evidence landed after s431 compiled the 20-entry
registry above (s432–s543 done at claim time, plus
`docs/CPU-LLMS-IDEAS.md` from s453, which the original
registry explicitly lacked). Original sections above are
not edited; corrections to them are recorded here as
supersessions, per rule 12.

### Hypotheses (s546, written before the systematic scan)

- U1 (new closures): 3–10 additional levers from s432–s543
  will pass the same strict closed criterion (measured
  null/negative/NO-GO/do-not-ship/ceiling-too-small, with
  an existing evidence dir) and be appended as entries
  21+. Most overnight probes will instead be candidates,
  exactness audits, or inconclusive-under-contention.
- U2 (false closures avoided): at least 5 apparent nulls
  in that range will fail the criterion (candidate,
  gated, design-only, inconclusive, or superseded form)
  and go to the s546 "Not closed" list, not the registry.
- U3 (CPU-llms): `docs/CPU-LLMS-IDEAS.md` (s453) will
  change at least one original-registry statement (its
  absence note) but will close no lever by itself —
  upstream numbers do not transfer (different model/
  hardware/denominator), so any closure still needs a
  local evidence dir.
- U4 (evidence): 100% of s546-appended entries cite a
  repo path verified to exist programmatically; every
  quoted number carries its source machine+thread label
  or is omitted.
- U5 (no silent reopen): no original entry 1–20 will be
  reopened by s432–s543 evidence in the same form/scope;
  any apparent contradiction will resolve as a different
  form, denominator, or ctx, recorded explicitly.

### Registry additions 21–30 (s546)

Same strict criterion and grouping rule as entries 1–20.

| # | Lever (closed scope) | Evidence | Why closed | Reopen only if |
|---|---|---|---|---|
| 21 | Q4_K prefill row-tile wider than n4 (n8/n16, portable SIMD) | `archive/perf-prefill-tile-s459/` | Exact all tiles; n8/n4 paired pp 0.9025, n16/n4 0.6541 [VM t1 contended], every round <1, decode A/A in gate; register/accumulator pressure, no quiet rerun owed | Dot form with different register budget (asm/VNNI-class) micro ≥1.03 paired vs n4 before integration |
| 22 | Prefill epilogue bias-free scale fusion / reassociation / dv hoist | `archive/perf-epilogue-s461/` | Measured NO-GO: FMA form inexact (56% lanes differ) for 1.02× of a ~0.5%-share epilogue (source share, no machine label); hoist exact, no gain (already CSE'd); register-accumulate exact in isolation, dies in loop-restructure arithmetic | Profile shows epilogue/out-RMW share ≫1% of prefill (e.g. T large enough out leaves L2), then quiet in-engine paired bench |
| 23 | f16 internal storage for norms/rope; bf16 rope storage as default | `archive/perf-f16-norm-rope-s451/` | Reject: f16 resident load 0.42× via only Rattle widening path [VM t1], rope lossy max err 2.44e-4; bf16 rope lossy 1.95e-3, speed-neutral. F16/BF16 norm *input* promote-at-load is the surviving exact form, not closed | Upstream cheap f16 widening measured ≥1.0× resident, plus a quality gate for rope loss; memory-only bf16 norm storage stays deferred, not dead |
| 24 | Online / block-online attention softmax in decode | `archive/perf-attn-online-s498/` | NO-SHIP extended: per-element 0.71–0.87×, block 0.83–0.96× shipped pairfused [VM t1] ctx128–8192; 32 zmm live-set spills (64–71 stack stores vs 0), saved traffic <1% of KV bytes; numerics would have passed | Register-blocking form (d-split heads) micro ≥1.0× vs pairfused; single-head online already dead via s474 pair-share 1.24–1.58× [VM t1] |
| 25 | KV f16 with f32 recent tail (`--kv f16tail` form) | `archive/bench-s499-kv-f16tail-hybrid/` | Do not build: recent tail is the wrong end; error sits in early K (sink) positions. Surviving form is f32 K-head 32–128 + f16 elsewhere, flag-only candidate, see "Not closed" | Evidence error mass moves to recent positions at target ctx/model, measured on real KV; tail form needs that, not a rerun |
| 26 | Breaking sequential repack streams: single-stream interleaved meta layout; rg-panel/K-outer cache-block loop order (decode matvec) | `archive/perf-repack-s483/`, `archive/perf-cacheblock-s486/` (extends entry 4) | Exact but interleaved 0.41–0.55× streaming [VM t1]; rgp2 0.73–0.76×, kout 0.38–0.44× streaming [VM t1], resident never flips sign. Shipped SoA + rg-outer/b-inner gives HW prefetcher clean sequential field streams | Layout/order preserving ≥3 clean sequential streams with streaming paired >1.02 beyond A/A; soa2p schedule (meta deferred) is a different, open form |
| 27 | Direct strided q8 quantize (write qs directly, stride-T stores) | `archive/perf-q8reuse-s467/` | Exact but E/A 1.93 (1.83–1.97 all shapes) [VM t1]; stride-T byte stores destroy scatter loop. Tiled-transpose D form (0.731×) is the surviving candidate | Store form avoiding stride-T byte scatter, micro ≤0.90× vs shipped quantize_repack exact |
| 28 | Priced-null decode micro-fusions as standalone rows: dequantized embed-row cache; residual+norm fuse; dispatch preresolution | `archive/perf-embedcache-s477/`, `archive/perf-norm-fuse-s476/`, `archive/perf-dispatch-s478/` | Embed cache saving ~0.005% decode [VM t1 modelled], ~188× below 1.01 gate; norm fuse worth 0.02% decode, fuse+recompute dead outright; dispatch removable bound ~0.056% decode [VM t1] and preresolved fn-pointers measured 1.7× slower (anti-win, do not do) | Bundle-only if the area is restructured for other reasons (embed LRU-64 / norm fuse / drop per-block `Instant` pairs); standalone reopen needs a profile share ≥1% |
| 29 | Heap-based MoE top-k routing (E≤1024, k≤32) | `archive/moe-topk-s539/` | Heap slower at all k≥4 random (k32 ×1.35–1.57) and all ascending (×1.15–3.05), wins only k=1 (source ratios, no machine label); insertion is final shape | Large-k regime revisit tries threshold-select, not heap; heap needs a measured crossover at target E/k first |
| 30 | Trimming KL outlier positions from quality gates | `archive/correctness-kl-outliers-s514/` | Do not trim: top4 = 49.3% of KL mass [VM t1], flips concentrate at outliers, top4 mean dnll +0.36 — outliers hurt the actual target; trimming hides real quality loss. Report top4-share with any KL gate instead | A gate statistic shown to predict dnll/flips better than mean+top4-share on the same corpus; trimming itself stays closed |

### Supersessions / challenges to entries 1–20 (s546)

- CPU-llms absence note (registry preamble, H2): superseded.
  `docs/CPU-LLMS-IDEAS.md` now exists (s453, ranked, Apache-2.0
  attribution, dead-end forms marked with entry numbers). Per
  U3 it closes nothing by itself; local evidence still governs.
- Entry 14 (KV-slab reuse): extended, not reopened. s464
  kvouter neutral, s502 q-register form 0.86× fine-grain
  contended ctx480 [VM t1], ~1.03× ctx1984 — exact slab reuse
  parked in all three forms (`archive/perf-attn-slab-s464/`,
  `archive/perf-kvslab-qreg-s502/`). Reopen condition unchanged:
  documented-order broadcast-GEMM only.
- Entry 4 (cache blocking): extended by entry 26 (s486
  rg-panel/K-outer forms lose 25–60% streaming [VM t1]).
- Entry 5 (software prefetch): **challenged, not reopened.**
  `archive/perf-prefetch-touch-s485/` micro harness: touch d16/d32
  paired 1.06–1.17 streaming [VM t1 contended], pf-d8
  1.04–1.13, replicated + duplicate control, exact — the
  s130/entry-5 null does not transfer to that harness/state.
  Engine form stays closed until the owed engine-side paired
  bench (touch at +1024 B, codegen-survival disassembly,
  gen_sha identical, quiet replication) clears >1.02; win may
  vanish without contention. Meta-touch and collapse
  distances (Q4 d4, Q6 d8) are closed sub-forms.
- Entries 2–3 (fused gate+up / SwiGLU+quantize): retested
  s465/s495/s466/s496, all exact, all speed-inconclusive
  under saturation — neither reopened nor re-closed; original
  verdicts stand, quiet rerun owed only if bundled.

### Not closed — s546 additions

- Prefetch-touch engine bench (above); soa2p schedule
  (`archive/perf-repack-s483/`, 1.03–1.13 streaming [VM t1] micro);
  tiled-transpose quantize D (`archive/perf-q8reuse-s467/`);
  f32 K-head KV hybrid flag (`archive/bench-s499-kv-f16tail-hybrid/`,
  KLm ~0.47× all-f16 at head128, ctx~1.1k proxy).
- Loader mmap: NO-GO upstream now, GO zero-fill kill
  (`archive/loader-mmap-s530/`; populate load ×0.586 vs best pread
  [VM t1 contended], cold loses, SIGBUS/soundness cost) —
  gated on triggers (≥1.7B/phone RAM blocker, quiet load
  bottleneck after zero-fill fix, upstream mmap landing),
  not a dead end.
- Inconclusive-under-contention, quiet rerun owed, not
  nulls: chunk-size sweep (`archive/bench-s463-chunk/`), gate+up /
  SwiGLU fusions (above), t2 threaded decode
  (`archive/bench-s489-t2-decode-confirm/`), min-bytes autotune
  (`archive/bench-s492-minbytes/`), load auto-cap
  (`archive/bench-s493-load-scale/`, `archive/bench-s531-parload-confirm/` —
  do not change `min(avail,4)` on current evidence),
  decode ctx2048 (`archive/bench-s523-decode-ctx2048/`, parked
  no-run), KV auto threshold (`archive/bench-s504-kv-threshold/`,
  keep T=4096 until quiet confirmation).
- Candidates/audits from s432–s543 that are wins or exactness
  work, not closures: decode2 promotion (Jon's call),
  prefix reuse, Q5_K/Q8_0 kernels, hybrid/Qwen38 synthetic
  candidates, tokenizer/loader/sampler audits. None may be
  cited as dead ends.

### Hypotheses checked (s546)

| # | Predicted | Measured | Verdict | What it changes |
|---|---|---|---|---|
| U1 | 3–10 new closures pass strict criterion | 10 entries (21–30), grouped by mechanism | Held, top edge | Registry now 30; append-only continues |
| U2 | ≥5 apparent nulls fail criterion | 15+ listed not-closed (touch, soa2p, D-quantize, K-head, mmap, 8 inconclusive benches, candidates) | Held | Each keeps its named gate |
| U3 | CPU-llms doc changes ≥1 statement, closes nothing alone | Absence note superseded; 0 entries rest on upstream numbers | Held | s453 forms still need local evidence to close |
| U4 | 100% appended entries cite existing path; numbers labelled/omitted | Verified programmatically at commit (see below); unlabelled source figures flagged in entries 22, 29 | Held | Cited dirs govern over summary lines |
| U5 | No entry 1–20 reopened same form/scope | None reopened; entry 5 challenged by s485 micro (different harness/state, engine bench owed), entries 4/14 extended | Held with challenge recorded | Prefetch engine bench is the one live threat to an original closure; until it clears >1.02 quiet+paired, entry 5 stands |

## Update s709 — entry 31 (2026-12-29 overnight, landing s698)

Landed by s709 from the s698 close (PR #382 merged the kill,
archive and row; the DEAD-ENDS entry + EPYC 9V74 stratum
existed only in closed duplicate PR #383's comment — this
section is that entry, append-only, numbers verbatim).

| # | Lever (closed scope) | Evidence | Why closed | Reopen only if |
|---|---|---|---|---|
| 31 | Decode TU row-group interleave g4 (and g2) on the s674 Q8K broadcast form | `archive/perf-tu-g4-s698/` | Exact (bad=0 every session) but below the >=1.05 engine gate on every clean stratum: [GH Actions t1 Xeon 6975P-C, run 52405703374] g4 excl-head 1.014-1.025; [GH Actions t1 EPYC 9V45, run 52405812043] g4 excl-head 0.943-0.971; [GH Actions t1 EPYC 9V74, run 52405974270] g4 excl-head 0.948/0.950/0.933/0.956/0.953 (5 sessions), incl-head 0.921-0.940, g2 excl-head 0.963-0.971, A/A excl-head 0.998-1.001, exact_bad=0. s674 register-broadcast already harvested the shared-load win the s676 exploratory g4 priced at 1.20-1.24x on the pre-s674 ab-load form; <1.02 kill line (reprio #1) met on EPYC strata, Xeon 1.02-1.05 park band also below gate. No engine candidate built, shipped residue untouched, no promotion | A decode form whose shared-load/ILP term is not already harvested by s674 (different layout or dispatch, e.g. s708 head Q6), with micro >=1.05 paired exact on a clean stratum before any engine work; re-running g4/g2 interleave on the s674 form hoping for a different CPU is not a reopen |
