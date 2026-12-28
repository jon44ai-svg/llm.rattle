# Lane 2 — DECODE next lever post-VNNI (plan only, 2026-12-28)

Scope: decode only, shipped `engine-v20-vnni` @ `adbfb77` (gen_sha
`6f9867799d6f`, rollback decode2), board 570/92/1/6 — todo 92, no
refill trigger; every task below dedupes against `BOARD-OPEN.md`
(existing-row mapping per task; claim/extend that row, do not add a
duplicate). North star: faster than ggml same machine+threads,
proofs never weakened, hypotheses pre-registered (rule 12), paired
labelled benches, archive rule 13 for any new evidence dir.
Lemonbuds = Lemonbuds/CPU-llms (Apache-2.0) + HF
Lemonbuds/T-Qwen4-35B-A3B-CPU-LLMs, via s453 map
`docs/CPU-LLMS-IDEAS.md`; ideas reimplemented with citation,
upstream ratios never used as local predictions.

## 0. Baseline arithmetic (why parity, not a win)

Model Qwen3-0.6B Q4_K_M: h1024, L28, ffn3072, nq16/nkv8/d128,
vocab151936, tied Q6 head. Matvec elems/token: per layer
q2.097M+k1.049M+v1.049M+o2.097M+gate3.146M+up3.146M+down3.146M
=15.729M; x28=440.4M; head 151936x1024=155.6M; total 596.0M
(matches perf-vnni-decode elem=595,984,384). Head = 26.1% of
elems and ~167.7MB of the 648.5MB TU layout (155.6MB u8 w +
12.2MB sc/d) = 25.9% of TU bytes/token. Embed row ~1KB/token, negligible (DEAD #28).

Bytes/token by layout: TU u8 unpacked 648.5MB (1.088 B/elem);
portable repack 457.7MB (0.768 B/elem, Q4 nib64 152B/256blk-rowgrp
+ Q6 r32-i8 276B); ggml orig Q4_K 144B/256=0.5625 B/elem, Q6_K
210B/256=0.820 B/elem, mix ~370-400MB/token. TU streams 1.42x
portable bytes and ~1.7x ggml bytes to buy unpack-free dpbusd.
s118: DRAM triad 38.10 GB/s [VM t1], ceiling ~97 tok/s vs ggml
37.89 — decode is kernel/instruction-bound, not DRAM-bound, so
extra bytes are affordable only where dpbusd throughput per byte
beats ggml's packed maddubs+unpack. That is machine-class
dependent, which is exactly the observed split: [GH Actions t1]
Xeon 52248069045 vnni/ggml dec 1.097, vnni/kvauto dec 0.9854,
pp 2.2151; EPYC 52243628725 vnni/ggml pp 0.8584/dec 0.6512,
forced-VNNI decode ~0.84x decode2 — hence measured dispatch.
[VM t1 contended] auto/off dec paired 1.214-1.223, pp 2.21-3.08.

The parity puzzle in one line: s329 quiet c_matvec=0.690 [VM t1]
(1.45x matvec, foreign 28.7-28.8 GB/s layout bytes vs rowlane
~14.2) at modelled matvec share 0.857 predicts c_step =
0.143+0.857*0.690 = 0.734, i.e. 1.36x decode. Observed paired
auto/off is 1.22x (c_step 0.82). Missing ~0.086 of step
(~11% relative) is the first decode lever hunt: it is not in
the kernel micro (shard bench excludes engine glue), so suspects
rank: (a) per-call activation alloc+copy in `matvec_q_rep`
(engine.rt:1564: `vec![0i8; cols]` + `vec![0f32; blocks]` on
every one of 197 matvec calls/token = 394 alloc/free + 288KB
zeroing + 288KB copy per token, vs portable path which reads
acts in place); (b) TU activation broadcast prep: `matvec512`
writes ab[blocks][64][64] = 4KB/block; sum blocks/token =
28*(4+4+4+8+4+4+12)+4 = 1124 blocks => 4.60MB ab writes/token
plus scalar bsum loops, none of it in c_matvec's favour on
small tensors (k/v: rows1024, ab prep 16KB vs w 1MB — 1.6%
bytes but scalar memcpy loop of 64*16 4B copies per block);
(c) greedy fused argmax lost under VNNI: `fused` requires
`wout.vnni_dec==0` (engine.rt:8254/8447), so VNNI greedy writes
607KB logits + argmax_masked_simd reads 607KB logits + 607KB
mask_bias vs s153 fused r32 argmax storing nothing — ~1.8MB
extra traffic + a second pass over vocab, est 0.5-1.5% step;
(d) single-accumulator dpbusd dependency chains inside the TU
(Q4: C=8 chained vpdpbusd per j, Q6: C=4, then serial S/M
mullo-add chains per j; latency-bound if throughput/latency
ratio > chain length — Lemonbuds multi-acc #3 territory);
(e) dispatch mis-picks: auto benches only wout (Q6, 3 reps) +
layer0 gate (Q4, 24 reps) and applies one global choice to all
197 tensors — small k/v/o shapes and Q4-vs-Q6 may want opposite
routes per machine, and 3 reps of an 18ms tensor under load is
a noisy coin on near-parity machines; (f) non-matvec share grew:
at c_matvec 0.69 the non-matvec 14.3% (norm/rope/attention/
sampler/quantize/resid) is 17.5% of the new step, and quantize
alone is re-paid per distinct input (attn in, o in, ffn in,
down in, head in = 5 quantizes/layer-token + head).

Verify-economics repricing (speculation): verify now rides the
VNNI prefill TU (T>=4, min_t=4; tails pad T%16 in {3,5,6,7} to
next rung B16/8/4/2/1). Draft k => verify T=k+1 positions.
Sweet spots k=3 (T4 exact) and k=7 (T8 exact); k=4 => T5 pads
to 8 (60% wasted lanes), k=2 => T3 pads to 4. Old gate (DEAD
#10): row-lane c(4)~4.2, vs VNNI decode c~2.94, break-even
alpha~0.73. New denominator: pp128 auto throughput ~2.2-3.1x
decode tok/s [VM t1 contended] => per-token prefill cost
~0.32-0.45 decode steps at T128 where weights amortize 128x;
at T4 weights amortize only 4x (162MB/token-equiv) but dpbusd
compute is unchanged, head matmat is 155.6M*T elems with
151936*T f32 logits out (2.43MB at T4). Plausible c(3)=
T_verify(4)/T_decode(1) in 1.2-1.9, c(7) in 1.7-2.6 — to be
measured, not assumed (P2-19). Break-even: E[tok/round]=
(1-alpha^(k+1))/(1-alpha) must exceed c(k)+draft_cost_steps.
k=3: c=1.5 => alpha*~0.34; c=1.9 => alpha*~0.50; c=2.2 =>
alpha*~0.59. k=7: c=2.2 => alpha*~0.55; c=2.6 => alpha*~0.63.
Prompt-lookup pooled 1.20 tok/round implies alpha~0.17 — still
dead. A real draft at alpha 0.5-0.65 (typical small-draft/MTP
range, upstream mechanism only) is now plausibly over the line
at k=3 — the opposite conclusion from DEAD #10's denominator.
That is a measurement task first, a download decision second.

## Top 5 ranked levers

1. **P2-01+P2-02 glue hunt**: profile c_step gap 0.734 predicted
   vs 0.82 observed; kill per-call alloc/copy + ab-prep scalar
   cost. Cheapest, exact, helps every machine incl. EPYC-portable
   hybrid. Expected recovery 3-8% decode if (a)+(b) dominate.
2. **P2-05 multi-accumulator TU kernel** (Lemonbuds #3): break
   dpbusd/S/M dependency chains, 2-4 independent accs. Only
   lever that moves c_matvec itself below 0.69 on Xeon/VM and
   possibly flips EPYC-class dispatch. Gate micro >=1.05 paired.
3. **P2-03 per-shape-class dispatch**: bench Q4/Q6 x small/large
   separately, route per tensor class; fixes EPYC hybrid RSS
   (both stores 1.11GB) only if a class flips, and stops a noisy
   2-tensor coin deciding 197 tensors. Expected 0-15% on
   near-parity machines, ~0 on clear-win VM — insurance + truth.
4. **P2-19 verify c(k) reprice + P2-20 draft alpha gate**: if
   c(3)<=1.9, alpha*<=0.50 and real-draft/MTP becomes the
   largest decode multiplier available (1.3-1.8x at alpha
   0.55-0.7, k=3: E=2.0-2.77 tok/round over c~1.5-1.9).
   Gated on Jo download/trust; measurement itself is free.
5. **P2-07 256-bit VNNI lane form**: ymm vpdpbusd lane=8 rows
   for double-pumped AVX512 (Zen4/EPYC class) and s133's VM
   streaming result (512 ~0.47x of 256 in maddubs form).
   Potentially flips EPYC decode from portable to VNNI; bytes
   unchanged, ab halves. Machine-class lever, Actions-priced.

Single first lever: **P2-01 (decode step profile + glue audit)**
— every other ranking above is arithmetic until the 0.086-step
gap is attributed; it is 1 bench session, exactness-free
(instrumentation behind flag), and its result reorders P2-02/
05/07/08 spend. Do not start kernel work before it reports.

## Task format

ID | wave/priority | depends | owner lane. Then files, steps,
H = pre-registered hypothesis (metric+label+range+why),
Gate = exact pass condition, Kill = stop condition,
Est = median (p10-p90) + class (A micro/bench, B TU kernel,
C engine integration, D gated/research), Risk, Board = existing
row mapping, Cite = Lemonbuds citation or none. All speed gates
paired same-session AB/BA, labelled [machine threads], gen_sha
`6f9867799d6f` + Paris + check.py ALL PASS for any engine change
unless the task explicitly changes numerics (then KL/ppl gate
named). Quiet = loadavg1<=1.5 sustained or Actions t1 slot.

## Wave 0 — attribute the gap (do first, parallel-safe)

### P2-01 Decode step profile: where the 0.086 went
W0/P0 | depends none | owner bench/decode.
Files: engine-v20-vnni/engine.rt (flag-gated timers only, in a
candidate copy), perf-vnni-decode/, new archive/perf-decode-profile-sNNN/.
Steps: (1) per-phase timers in decode step: quantize (by input
site), TU matvec by tensor class (qkv/o/gateup/down/head),
portable fallback matvec, norm, rope, attention (ctx128/512/
2048), resid/swiglu, logits+argmax/sampler, embed, alloc/copy
glue inside matvec_q_rep (time vec alloc+copy separately),
TU ab-prep (instrument via TU-side counter build or subtract
kernel-only micro). (2) Runs: --vnni all/off/auto, pp128/gen128
and gen512, [VM t1] quiet + [GH Actions t1] both machine
classes if slot allows. (3) Reconcile: sum phases vs step,
c_step vs 0.734 model, per-class c vs s329 aggregate 0.690.
H: glue (alloc/copy+ab-prep)+argmax-pass = 0.03-0.09 of step
[VM t1]; head share 24-30% of step; non-matvec 15-20% of
VNNI step; attention <3% at ctx<=512, 6-12% at ctx2048.
Why: arithmetic in section 0; s410 matvec share 85.9% pre-VNNI.
Gate: phase sum within 3% of step; gap attributed to named
phases summing >=0.06 of the 0.086, or model corrected with
measured shares. Kill: timers perturb paired decode >2%
(A/A with flag on/off) — switch to sampling profiler only.
Est: 60m (35-120m) class A. Risk: contended VM absolutes —
paired/medians only, Actions for machine-class split.
Board: extends s642/s643 (decode ctx512/2048 quiet) + s646
(sampler idle2); new row only for profile dir. Cite: none
(bench discipline Lemonbuds #18 already adopted locally).

### P2-02 Kill per-call activation alloc/copy in TU route
W0/P0 | depends P2-01 (confirm share) | owner decode.
Files: engine-v20-vnni/engine.rt matvec_q_rep + callers;
vnni_decode.h unchanged (qs/ad pointers already).
Steps: (1) persistent scratch qs/ad buffers owned by decode
state, sized max cols/blocks, reused across all 197 calls;
zero-init removed (copy overwrites cols exactly). (2) Better:
quantize_input writes contiguous qs/ad directly for TU-bound
inputs (acts layout is the only reason for the copy) — keep
Q8K acts for portable/shared inputs, dual-write only where
consumer is TU-only (o/down/head inputs; qkv/gateup shared).
(3) Exactness: same qs/ad bytes => bitwise same TU output.
H: paired decode auto/all vs shipped 1.02-1.06x [VM t1] if
P2-01 glue share >=0.03; 1.00-1.01x if glue <0.01 (then kill).
Why: 394 alloc/free + 576KB zero+copy per token removed.
Gate: gen_sha identical all modes, check.py PASS, paired
median >=1.02 [VM t1 quiet] or >=1.015 [GH Actions t1 Xeon].
Kill: <1.01 paired quiet — keep scratch (hygiene) only if
zero-risk, close lever, do not chase dual-write.
Est: 45m (25-90m) class C. Risk: scratch lifetime vs threaded
decode (P2-14) — per-thread scratch from day one.
Board: no existing row (new, justified by P2-01); neighbours
s587 simd quant fused, s599 quant partition. Cite: none.

### P2-03 Per-shape-class measured dispatch (replace 2-tensor coin)
W0/P1 | depends none (parallel P2-01) | owner decode/bench.
Files: engine.rt vnni_bench_decode + routing application
(~7905), README dispatch section.
Steps: (1) bench 6 classes: Q6 head (151936x1024), Q4 gate
(3072x1024), Q4 down (1024x3072), Q4 q (2048x1024), k/v
(1024x1024, type as loaded), o (1024x2048); reps scaled to
~50ms/class, interleaved AB/BA, median of per-rep ratios not
sum-of-times (current `tu1+tu2<po1+po2` weights wout 18ms x3
vs gate 2.3ms x24 — head dominates the coin). (2) Route per
class (vnni_dec per tensor already supported); print class
table. (3) RSS consequence: portable store droppable only if
all classes pick TU; if mixed, keep both stores but only for
portable classes (partial drop: repack only portable-routed
tensors — already the need_portable_all logic, refine to
per-class). (4) Hysteresis: class picks portable unless TU
wins by >=2% (load noise, thermal).
H: [VM t1] all classes TU (no change, validates); [GH Actions
EPYC] >=1 class (predict Q6 head or small k/v) picks portable
while another picks TU, or all-portable confirmed with margin
>5% per class; [Xeon] head TU margin < gate margin.
Why: EPYC forced-VNNI 0.84x decode2 is an aggregate; classes
differ in rows (ab-prep amortisation), type (C=8 vs 4 chain),
and bytes/elem (Q6 portable 276B vs TU 1.088B/elem is the
worst byte inflation; Q4 portable 152B/grp vs TU similar).
Gate: dispatch table printed + gen_sha all modes; on EPYC
Actions, auto decode >= max(all,off) paired -1% and >=0.97x
decode2; load bench_s <=0.5s. Kill: classes unanimous on 3
machine classes with >10% margins — keep global coin, close.
Est: 90m (45-180m) class C. Risk: Actions machine lottery
(Xeon vs EPYC per run) — label CPU model in banner, never
compare across runs unpaired. Board: extends s593 minbytes
class autotune (same idea, decode-TU form); s38 threading
decision untouched. Cite: none (s133 measured-dispatch rule).

### P2-04 Fallback-share audit: tensors TU cannot serve
W0/P2 | depends P2-01 | owner decode.
Files: engine.rt vnni_build_one eligibility (rows%16, cols%256,
type 4/6), load banner.
Steps: enumerate all 197+emb tensors: TU-built vs fallback,
fallback reason, fallback bytes and modelled step share
(elems share x portable c). Check untied-emb and any Q8_0/F16
tensors in other quants (Q5_K/Q8_0 kernels s437-s441 restored
— TU has no type for them: decode of those quants is fully
portable today, silently). Print fallback share in banner.
H: Q4_K_M fallback = 0 tensors (README auto q4=q6=fallback=0);
share risk is other-quant only. Why: shipped evidence.
Gate: banner prints fallback tensors/bytes/elem-share; docs
state per-quant decode route. Kill: none (audit); if fallback
elem-share >2% on a supported quant, spawn kernel row.
Est: 30m (15-60m) class A. Risk: none. Board: s583 Q8 matvec
integrate probe is the Q8_0-form neighbour — coordinate, do
not duplicate. Cite: none.

## Wave 1 — kernel form (c_matvec below 0.690)

### P2-05 Multi-accumulator TU matvec (ILP audit + 2/4-acc forms)
W1/P0 | depends P2-01 | owner kernel.
Files: perf-vnni-decode/vnni_decode.c (prototype first),
engine-v20-vnni/vnni_decode.c (only on gate pass), bench.c.
Steps: (1) disassembly audit: count dependent vpdpbusd chains,
S/M mullo-add chains, load ports per g16 iteration in shipped
matvec512 (Q4: J=8 j-iterations x C=8 chained dpbusd + 2 mullo
+2 add serial into S/M; Q6: J=16 x C=4 + sub/mullo/add).
(2) Forms: acc[j%2]/acc[j%4] independent dpbusd chains with
per-j scale applied into 2/4 partial S (and M) accumulators,
combined at block end — integer addition is associative, so
S/M bitwise identical; f32 epilogue untouched. (3) Also
interleave two g16 row-groups (independent outv/S/M) if regs
allow (zmm budget: 4 acc+2 S+2 M+scale/min/w/ab ~14 live).
(4) Micro paired vs shipped TU on aggregate shards + per-class
shapes, [VM t1] quiet + Actions Xeon/EPYC.
H: micro c vs shipped TU 0.88-0.96 [VM t1] Q4 shapes, 0.92-1.00
Q6 (shorter chain, epilogue-heavier); EPYC gain >= VM gain
(double-pumped 512 makes latency relatively worse). Why:
vpdpbusd latency ~5cyc vs throughput 1-2cyc class-wide; single
chain caps at 1/latency per j-group while loads stream.
Share arithmetic: matvec is ~0.69*0.857/0.82=72% of VNNI step;
micro 0.92 => step c 0.82*(0.28+0.72*0.92)=0.773 => +6.1%
decode. Gate: bitwise bad=0 oracle+shards; paired micro
median <=0.95 aggregate [VM t1] and <=1.00 on EPYC Actions;
then engine paired decode >=1.03, gen_sha identical.
Kill: micro >0.98 quiet both types — latency not binding,
close and record in DEAD-ENDS as form-specific null.
Est: 2.5h (1-5h) class B. Risk: compiler re-serialises or
spills; check asm, use intrinsics explicitly. Foreign-C trust
scope unchanged (same TU, Jo-approved surface).
Board: s284 is proved-crate 4-acc maddubs (different surface,
proof rework) — this is foreign-TU form; cite s284, do not
merge rows. Cite: Lemonbuds #3 multi-accumulator ILP
(ternary narrow.h / qwen4 #8/#10), reimplemented.

### P2-06 Activation-broadcast prep elimination (ab diet)
W1/P1 | depends P2-01 | owner kernel.
Files: vnni_decode.c matvec512 prep loop; vnni_prefill.c
(share check — prefill builds its own bsum, no ab).
Steps: current prep scalar-copies qs into ab[blocks][64][64]
(4.60MB writes/token, 1124 blocks) so each dpbusd loads a
64B ab line whose 16 lanes repeat the same 4 act bytes.
Forms: (a) _mm512_set1_epi32 broadcast of the 4B act chunk
directly in inner loop (register broadcast, no ab at all —
load qs 4B scalar per gc, broadcast; w stream unchanged);
(b) pre-broadcast once per distinct input in engine scratch
(shared qkv/gateup inputs prep once, not per tensor: prep
count/token drops 197->~85 distinct inputs, ab writes
4.60MB->~2.0MB); (c) SIMD prep (shuffle-based) if (a) loses.
Price each micro per class; small tensors (k/v rows1024:
prep 16KB vs w 1MB) vs head (prep 16KB vs w 155MB) differ.
H: form (a) micro 0.94-1.00 vs shipped on gate/down shapes,
0.98-1.02 head [VM t1]; net step +1-4% if P2-01 prep share
>=0.02. Why: removes 4.6MB write + re-read traffic and scalar
memcpy loop; costs a broadcast uop per dpbusd.
Gate: bitwise bad=0; aggregate micro <=0.97 paired quiet;
engine decode >=1.015 paired, gen_sha identical.
Kill: (a) and (c) both >0.99 micro — prep is hidden under
streaming, close; keep (b) only if P2-01 shows prep >=0.03.
Est: 2h (1-4h) class B. Risk: broadcast port contention with
dpbusd on some cores — per-machine dispatch (P2-03) may need
prep-form as a class axis. Board: no row; neighbour s587.
Cite: Lemonbuds #2 unpack-free operand form (methods #4)
mechanism only; #14 paced streams DEAD #5, not this.

### P2-07 256-bit VNNI lane form (ymm, lane=8 rows)
W1/P1 | depends P2-03 (class margins) | owner kernel.
Files: new perf-vnni256/ prototype, vnni_decode.c/h ABI
extension only on gate pass (layout w identical u8; lane
grouping 8 vs 16 changes w interleave — separate layout or
stride-compatible subset, price RSS if second copy).
Steps: (1) ymm vpdpbusd kernel, 8-row lanes, multi-acc from
P2-05, broadcast acts (P2-06 form a). (2) Micro vs 512 TU +
portable per class [VM t1] + Actions EPYC/Xeon. (3) Dispatch:
auto benches 256 as third route per class.
H: [EPYC Actions] 256 c vs portable 0.85-1.00 (vs 512 forced
~1.19 implied by 0.84x decode2) — Zen4-class double-pumping
makes 512 throughput = 2x256 with worse latency/freq; [VM t1]
256 within 0.95-1.10 of 512 (s133 streaming 512 ~0.47x of 256
was maddubs form, do not transfer the number, only the
warning); [Xeon] 512 wins. Why: width is a machine-class
property, dispatch is measured (DEAD #12 widest-first).
Share: flipping EPYC decode portable->256 at c_matvec 0.90
=> step 0.143+0.857*0.90=0.914 vs portable 1.0 => +9.4%
decode there and portable store droppable (RSS 1.11->0.66GB).
Gate: micro <=0.95 vs best existing route on >=1 machine
class paired, bitwise bad=0; engine auto picks it only there.
Kill: 256 never beats min(512,portable) by >2% on any class
— close, EPYC stays portable-hybrid by design.
Est: 3h (1.5-6h) class B. Risk: second layout copy RSS if
w interleave incompatible — design w as [g8] pairs so 512
reads two g8 groups; verify stream sequentiality both ways.
Board: s32 Q6 asm maddubs + s284 proved dot are proved-surface
neighbours; this is foreign TU. Cite: Lemonbuds #3 ILP +
#16 same-bits ISA variants (tiles.h/avx2.h) mechanism.

### P2-08 Q6 head specialisation (26% of step deserves its own kernel)
W1/P1 | depends P2-01, P2-05 | owner kernel/decode.
Files: vnni_decode.c (type6 path), engine.rt head call site,
perf-vnni-decode bench shapes.
Steps: head is 151936x1024 Q6, blocks=4, J=16, C=4: per g16,
64 dpbusd + 16x(sub+mullo+add) epilogue + 4 f32 terms.
Epilogue:acc ratio is worst of any tensor. Forms: (a) fold
32*bsum correction: S_j uses acc-32*bsum6[j]; precompute
corr = sum_j sc_j*32*bsum6[j] is per-row (sc varies by row)
— cannot hoist out of lanes, but can restructure to
mullo(sc,acc) summed then subtract mullo(sc,32*bsum) summed:
same op count, better ILP with P2-05 partials. (b) Fused
greedy argmax in TU: per g16 compute outv, mask_bias add,
track lane max + index (compare/blend), return argmax only —
restores s153 property under VNNI, no 607KB logits write/read;
sampling/debug/score keep full logits. Tie-break first-max
must match argmax_masked_simd exactly (strict >).
(c) Split head dispatch from layer dispatch (P2-03 class).
H: (b) alone +0.5-1.5% decode greedy [VM t1] (1.8MB traffic +
pass removal at ~28GB/s layout-equiv ~0.06ms vs step ~25-35ms
contended / ~13ms quiet-equiv — honestly small, price it);
(a)+P2-05 head micro 0.90-0.97. Why: head share 26% x micro
0.94 => +1.6% step. Gate: argmax ids identical on gen128 +
synthetic tie cases; paired decode greedy >=1.01 for (b)
bundle, gen_sha identical. Kill: (b) <1.005 paired — keep
only if zero-risk; glance/prune forms stay DEAD #15, do not
re-propose. Est: 2h (1-4h) class B/C. Risk: mask semantics
(generatable/stop ids) at TU boundary — pass bias pointer,
exactness gate on masked argmax. Board: s609 logits sampler
fuse (portable form), s596 range split logits t2. Cite:
Lemonbuds #12 glance DEAD locally; #13 probabilistic head
search DEAD-adjacent — explicitly not those.

### P2-09 Bytes/token: nibble-packed TU weights (unpack in kernel)
W2/P2 | depends P2-05, P2-07 | owner kernel.
Files: perf-vnni-decode/ prototype layout v2.
Steps: TU w is u8/elem (648.5MB); Q4 u in 0..15 fits nibble,
Q6 u in 0..63 needs 6 bits. Packed forms: Q4 two rows' u per
byte? dpbusd needs u8 lanes — unpack via shuffle/and/shift
per load (2-3 uops per dpbusd) halving Q4 w bytes; Q6 6-bit
packing is DEAD #7 slim form (hi2 unpack killed it portable;
VNNI dot was its named reopen condition — this is that test).
Price: bytes/token 648.5 -> Q4 share packed: Q4 elems ~?
(per-quant mix from P2-04) est saving 120-180MB/token
(18-28% stream) for +2 uops/64B. Kernel-bound regime (s118)
says uops bind, bytes don't — hypothesis is therefore
negative on VM/Xeon, maybe positive EPYC (byte-inflation is
why portable wins there: portable Q6 0.82B/elem vs TU 1.088).
H: micro vs u8 TU 1.00-1.12 [VM t1] (slower), 0.92-1.02
[EPYC Actions]. Gate: <=0.97 paired on >=1 class to proceed;
RSS saving alone does not pass (RSS already 0.66GB).
Kill: >1.00 everywhere — close with DEAD #7 extension note.
Est: 3h (1.5-6h) class B. Risk: layout v2 doubles dispatch
surface. Board: s581 Q6 roofline stage2 neighbour.
Cite: Lemonbuds #2 tuple/unpack-free (duo.h/panels.h) —
surviving form is packed-operand dot, not portable tile;
#15 compact weights gated/out-of-scope for fair ratio.

### P2-10 Touch-prefetch engine bench (DEAD #5 challenge, owed)
W1/P2 | depends none | owner kernel/bench.
Files: archive/perf-prefetch-touch-s485/ (micro 1.06-1.17
streaming [VM t1 contended]), engine candidate TU + portable
matvec touch at +1024B ahead, disassembly check.
Steps: exactly the owed bench from DEAD-ENDS s546: touch
form in engine (TU w stream and portable stream separately),
codegen-survival disassembly, gen_sha identical, quiet paired
replication [VM t1] + Actions EPYC/Xeon. Distances d8/d16/d32
cachelines; meta-touch and collapse distances already closed
sub-forms, do not retry.
H: engine paired 0.99-1.03 [VM t1 quiet] (micro win partly
contention artefact); EPYC 1.00-1.05 if HW prefetcher weaker
on 1.42x-inflated stream. Why: s485 replicated micro vs s130
null; engine stream interleaves 197 tensors + ab prep.
Gate: >1.02 paired quiet on >=1 class, exact, to adopt
(per-class dispatch flag). Kill: <=1.01 everywhere — DEAD #5
stands unchallenged, record closure of challenge.
Est: 90m (45-180m) class B/C. Risk: touch loads pollute L1
on small tensors — class-gate by rows>=2048. Board: s585
prefetch d16 candidate is this row — claim it. Cite:
Lemonbuds #14 paced streams DEAD #5 locally; touch is the
different form with local micro evidence, not upstream ratio.

### P2-11 Non-matvec diet: quantize/norm/rope/resid/swiglu share
W1/P2 | depends P2-01 | owner decode.
Files: engine.rt quantize_input, norm/rope/attention call
sites; archive/perf-q8quant/ (SIMD quant 1.11x micro, blocked
on upstream f32->i32 cast), DEAD #3 fused swiglu-quant,
#28 norm-fuse 0.02% / dispatch 0.056% priced nulls.
Steps: only what P2-01 shows >=1% share: candidates in order
(1) quantize: 5 sites/layer + head; qs/ad direct-write
(P2-02 dual-write) + SIMD cast workaround pricing; shared
inputs already quantize once (qkv, gateup) — verify o/down/
head inputs not re-quantized after resid. (2) resid+norm:
bundle-only per DEAD #28, do only if touching anyway.
(3) swiglu: DEAD #3 fusion destroys autovectorization —
standalone swiglu vector audit only. (4) rope: fusedrope
candidate ceiling ~0.2% decode (DEAD not-closed) — bundle.
H: quantize share 2-5% of VNNI step [VM t1]; best exact form
recovers 30-50% of it => +0.7-2.5% decode. Why: quantize
bytes are tiny (288KB/token) but scalar f32->i8 per elem x
~150K elems/token with amax pass = 2 passes.
Gate: per-form micro >=1.15 exact + engine paired >=1.01,
gen_sha identical (quantize output bytes identical).
Kill: P2-01 non-matvec total <12% and quantize <1.5% — close
wave, matvec is the whole game. Est: 2h (1-4h) class C.
Risk: numerics drift if quantize rounding changes — byte-
identical qs/ad gate. Board: s575 norm fuse quiet, s587 simd
quant fused, s602 swiglu dfact, s603 resid fsimd, s605 norm
quant guard, s606 rope kv fuse, s608 embed norm fuse — claim
the matching row per form, bundle verdicts. Cite: none.

### P2-12 Sampler temperature path cost (temp>0 decode)
W2/P2 | depends P2-01 | owner decode.
Files: engine.rt sample_token/select_topk_masked (7127/7073),
sampler/ dir.
Steps: greedy is north-star bench, but temp/top-k is product
decode: full logits (607KB) + topk scan over 151936 + softmax
over k. Price temp0.7/topk40/top-p vs greedy paired; forms:
fused top-k in TU head epilogue (per-g16 local top-k merge,
exact same candidate set/order), avoid mask scan duplication
(sample_token scans vocab up to 3x: top5 loop, select_topk,
softmax). Seeded ids must stay identical (s154 property).
H: temp path costs +2-6% step vs greedy [VM t1]; fused/local
topk recovers half. Why: 151936-elem scalar-ish scans x2-3
vs head matvec 155M elems — scans are ~0.3% elems but scalar
branchy. Gate: seeded-id identical suite + paired temp
decode >=1.02. Kill: temp overhead <1% — close, greedy-only
optimisation is honest. Est: 90m (45-180m) class C.
Risk: RNG stream/order changes — ids gate is absolute.
Board: s646 sampler idle2, s609 logits sampler fuse, s634
sampler seeded2, s655 sampler topp2. Cite: Lemonbuds sampler
shaping (ternary #11/#13) noted-not-ranked upstream; no
quality shaping here, speed only.

### P2-13 Long-ctx decode attention share + KV form
W2/P1 | depends P2-01 | owner decode/kv.
Files: engine.rt attn_decode_simd/_f16, perf-attention/,
DEAD #8 per-row Q8 KV, #9 kchan128 speed, #19 f16 short-ctx,
#24 online softmax, #25 f16tail; s420 longctx f16 bench owed.
Steps: (1) attention share curve ctx128/512/1024/2048/4096/
8192 f32 vs f16 vs auto(T=4096) paired [VM t1] quiet +
Actions; KV bytes/token f32 229376B, read per decode step =
ctx*229KB (ctx4096 => 940MB KV read/step — exceeds weight
stream 648MB; attention becomes the stream). (2) s420 owed
f16 speed at ctx4096 (RSS halving exact, speed no-run x4).
(3) f32 K-head hybrid flag (s499 form, KLm ~0.47x all-f16)
only if f16 speed wins and quality gate needs it.
H: attention share ctx512 2-5%, ctx2048 8-15%, ctx4096
18-30% f32 [VM t1]; f16 paired vs f32 ctx4096 1.05-1.20
(bytes halve, convert cost amortises), ctx512 0.95-1.00
(DEAD #19). Why: KV read bytes vs weight bytes crossover
ctx~2800 f32 / ~5600 f16. Gate: auto threshold set from
measured crossover (keep T=4096 until quiet confirmation,
s504); f16 default only where paired >=1.02 + KL gate.
Kill: f16 ctx4096 <1.00 quiet — threshold stays, long-ctx
lever moves to P2-21 sampled attention (approximate, gated).
Est: 2h (1-4h, memory-gated) class A/C. Risk: VM RAM/quota
no-runs — Actions slot or honest park. Board: s420, s610
f16 K-head, s611 q8tail, s614 longctx RSS, s615 auto cap,
s642/s643 decode ctx benches. Cite: Lemonbuds #7 per-dim q8
KV + f16 tail (far.h) surviving form s422; #8 sampled attn.

## Wave 2 — threading, layout, trust surface

### P2-14 Threaded decode t2/t4 with TU (fair-thread north star)
W2/P1 | depends P2-02 (per-thread scratch), P2-03 | owner threading.
Files: engine.rt decode loop + matvec_q_rep, TU ABI (handle
scratch ab/pad_* is per-mat shared state — NOT thread-safe as
shipped: concurrent vnni_matvec on same handle races ab;
row-range split needs per-thread ab or ab-free form P2-06a),
docs/THREADPOOL-DESIGN.md, DEAD #11 dispatch granularity.
Steps: (1) row-split matvec across t2 (head/gate/down first,
small k/v single-thread below minbytes), spin-gen pool
(existing), false-sharing audit (s592). (2) Paired vs ggml
t2/t4 same machine — north star is comparable hardware, t1
parity + t2 loss is still a loss. (3) Quota honesty: VM
1.5-CPU quota caps t2 locally; Actions t2/t4 is the priced
surface, VM numbers labelled contended/quota-bound.
H: [GH Actions t2] decode vs t1 1.35-1.70x (streaming +
kernel-bound mix, s118); vs ggml t2 ratio within 0.95-1.05
of t1 ratio. Why: bytes/token fixed, cores add dpbusd
throughput until DRAM 38GB/s-class ceiling (648MB/token at
38GB/s = 58 tok/s TU-layout ceiling vs ggml-layout ~95).
Gate: paired t2 vs ggml t2 reported with CPU label; adopt
only if ratio >= t1 ratio -0.02 and absolute >=1.3x t1.
Kill: t2 <1.15x t1 on unquota'd Actions — bandwidth/quota
binds, close threading decode, keep t1 focus.
Est: 4h (2-8h) class C. Risk: TU scratch races, pool wake
latency (s595), argmax reduction order exactness.
Board: s590 t2 decode quiet, s592 false sharing, s593
minbytes autotune, s595 pool wake, s596 logits split, s598
attn partition, s599 quant partition, s644 t2 fair — claim
s590 as parent, others as sub-verdicts. Cite: Lemonbuds #9
stages-without-barriers (methods #8) — contention form only,
DEAD #11 dispatch-count form stays closed.

### P2-15 RSS/layout: hybrid-store price and drop conditions
W2/P2 | depends P2-03 | owner decode/loader.
Files: engine.rt load/routing (~7772-7960), vnni_mat_bytes.
Steps: states today: TU-wins auto/all RSS ~0.66GB (TU 648.5MB
+ KV/acts); portable-wins auto/prefill/decode modes ~1.11GB
(both stores); off 0.47GB. Tasks: (1) per-class partial
portable drop (P2-03) — repack only portable-routed classes,
RSS = TU + portable-subset; measure EPYC-class RSS. (2) TU
scratch diet: pad_qs/pad_ad/pad_out per mat (pad_out rows*8*4:
head 4.86MB, aggregate est 15-25MB) + ab blocks*4KB per mat
(aggregate ~4.6MB) — share one scratch arena across mats
(single-thread decode; per-thread under P2-14). (3) Create-time
HWM 867MB auto (representative portable copies + TU build
scratch) vs end 662MB — stream representative bench without
full wout portable copy (bench on TU + portable micro from
orig bytes?) or free before TU build of remaining tensors.
(4) Embed: tied head TU serves embed row; untied emb TU-built
but never matvec'd — price embed-only layout (orig Q6 bytes
155MB-class vs TU 167MB) for untied models.
H: (2)+(3) HWM 867->700MB class, end RSS -15-30MB, speed
neutral paired 0.995-1.005 [VM t1]. Gate: RSS/HWM printed,
gen_sha identical, no paired regression >0.5%.
Kill: scratch sharing races prefill pad path — keep per-mat,
record bytes as accepted. Est: 2h (1-4h) class C.
Risk: dropping portable removes fallback if dispatch
re-picks (thermal) — dispatch is load-time final, document.
Board: s589 origdrop load parallel, s652 mmap zero-copy
(gated), s614 longctx RSS model. Cite: none.

### P2-16 Proved-surface decode kernel (trust exit ramp)
W3/P2 | depends P2-05 verdict | owner proved/kernel.
Files: crates/ proved vpdpbusd dot (s284 landed PRs
#308-311), s285 bench owed, DEAD not-closed proved-asm.
Steps: foreign TU is Jo-approved UNPROVED; proved path is
the long-term replacement only if it reaches c_matvec parity.
(1) s285 bench proved dot vs TU micro per class. (2) s284
remaining 4-acc unroll proof rework — schedule only if (1)
within 10% of TU. (3) Engine wiring behind same dispatch
class table (P2-03) so proved/TU/portable are three routes.
H: proved dot micro c vs TU 0.95-1.15 [VM t1] (asm fn call
overhead per block vs TU inlined loop). Gate: <=1.02 vs TU
aggregate to justify proof-rework spend; exactness by proof
+ gen_sha. Kill: >1.10 — proved kernel stays crate-level,
TU remains shipped decode, revisit on upstream surface.
Est: bench 1h (0.5-2h) class A; unroll+proof 1-2d class D.
Risk: proof weakening pressure — absolute no; foreign label
stays until proved route actually ships. Board: s284, s32
Q6 asm maddubs, s620/s621 q4k/q6k CI exact asserts.
Cite: Lemonbuds #16 same-bits/proof discipline mechanism.

### P2-17 Tuple/pair operand form surviving test (Q6 unpack-once)
W2/P3 | depends P2-09 | owner kernel.
Files: archive/perf-prefill5/ s408 (Q6 unpack-once pair exact,
1.140/0.885 vs gate 1.15 [VM t1]), s404 Q4 n8 ~0.995.
Steps: decode-form only: pair of rows sharing unpacked u6
stream in portable kernel for machines without VNNI
(EPYC-portable route, older CPUs, phone NEON analogue).
Quiet rerun owed since s408; do not integrate on contended
evidence. H: quiet paired vs r32-i8 0.98-1.08 [VM t1] —
below 1.15 gate predicted, close honestly if so.
Gate: >=1.10 quiet paired to reopen integration; else
record null, DEAD #2/#7 forms stay closed.
Est: 90m (45-180m) class A/B. Risk: spending on portable
route if P2-07 flips EPYC to VNNI-256 — sequence after P2-07.
Board: s581 Q6 roofline, s561 Q6 tile R8 (prefill form).
Cite: Lemonbuds #2 tuple kernels (triple.h/duo.h) — local
surviving form is unpack-once pair, ternary table lookup
does not transfer to Q4_K/Q6_K alphabets.

### P2-18 Embed-row + first-norm latency (small, bundle-only)
W3/P3 | depends P2-01 | owner decode.
Files: vnni_embed_row (scalar per-elem, 1024 iters), engine.rt
embed call sites. Steps: price embed+norm0 share; SIMD embed
dequant (vector gather from lane layout is strided — price
transpose-once embed copy 1024 f32 x vocab? No: 622MB f32,
dead on bytes; Q6-orig row copy 210B/block x4=840B/row read
scalar is already tiny). Only bundle if P2-01 share >=0.5%.
H: share 0.05-0.3% step [VM t1] (DEAD #28 cache 0.005%).
Gate: bundle-only, no standalone row. Kill: share <0.5%.
Est: 30m class A. Risk: none. Board: s155 embed Q6 bench
(blocked, Jo go-ahead), s608 embed norm fuse.
Cite: none.

## Wave 3 — speculation repriced (measure before any download)

### P2-19 Verify cost c(k) on VNNI prefill path (the reprice)
W1/P0 (parallel Wave 0/1) | depends none | owner bench/decode.
Files: engine-v20-vnni prefill path (matmat_any T>=4 TU,
quantize_repack, chunk attention), archive/perf-verify-vnni/
s339 (old c), DEAD #10.
Steps: (1) synthetic verify rounds: T=k+1 positions through
full engine step (matmat all tensors incl head logits T x
vocab, attention with KV append, quantize_repack, sampler
argmax per position), k in {1,2,3,4,7,8,15}, paired vs k=0
decode step same session [VM t1] quiet + Actions Xeon/EPYC.
Note k=1,2 fall below min_t=4 (portable/per-token verify —
price separately, likely c(1)~1.6-2.0, c(2)~2.2-2.8).
(2) Break out head share of verify (155.6M*T elems, logits
out 607KB*T) and attention share at ctx128/1024.
(3) Publish alpha*(k) table from measured c(k).
H: c(3)=1.35-1.90, c(7)=1.80-2.60, c(4)=2.3-3.1 (pad to 8,
worse than c(7) per token — falsifiable padding signature),
c(15)=2.6-3.8 [VM t1]. Why: weight bytes amortize /T,
dpbusd elems scale xT, pp128 per-token cost 0.32-0.45 step
at T128 bounds c(k)/(k+1) from below as k grows.
Gate: c(k) paired medians with ranges, alpha* table in
evidence dir; decision input to P2-20. Kill: none (measure);
if c(3)>2.6, alpha*>0.68 and speculation wave closes
without draft spend — that is a successful kill.
Est: 2h (1-4h) class A. Risk: verify attention/KV-append
exactness vs decode (bitwise per position required for
greedy accept logic; prefill TU column bitwise = decode
matvec by construction, attention order must match).
Board: DEAD #10 reopen condition is exactly this + alpha;
no open row — new row justified. Cite: Lemonbuds #4
draft/MTP pass-cost-aware guess count (methods #1, qwen4 #5).

### P2-20 Real draft / MTP alpha gate (gated: Jo download decision)
W3/P1 | depends P2-19 c(k), Jo go-ahead | owner decode/research.
Files: archive/perf-mtp/ (design, download-gated), s426/s427
copy-acceptance NO-GO/gated chain.
Steps: options priced before any download: (a) MTP head —
Qwen3-0.6B ships none here; MTP exists on larger Qwen
variants (model change = new north-star denominator, Jo
call). (b) Small draft model (e.g. 0.1-0.2B-class Qwen,
download + licence + RAM: draft TU/portable bytes add to
RSS, draft step cost d steps/token drafted). (c) Self-draft
early-exit / layer-skip: DEAD-adjacent upstream (layer
skipping dead-end upstream + quality gate) — do not propose
without KL gate. Measure alpha on fixed corpus (prose/code/
chat/edit mixes separately) with greedy verify exactness:
accepted tokens bitwise = plain greedy ids.
Economics: gain = E[tok/round]/(c(k)+k*d) vs 1.0 plain;
k=3, c=1.6, d=0.08 (draft ~5% elems + overhead): denom 1.84;
alpha=0.55 => E=2.05 => 1.11x; alpha=0.65 => E=2.35 =>
1.28x; alpha=0.75 => E=2.73 => 1.48x. Temp sampling needs
rejection-sampling exactness (distribution-preserving) —
greedy first, temp form is separate gate.
H: alpha prose 0.45-0.65, code 0.55-0.75, chat 0.40-0.60
for a same-family small draft (mechanism prior, not upstream
ratio). Gate: measured alpha > alpha*(k)+0.07 margin on
>=2 workload mixes + end-to-end paired decode >=1.15x
[VM t1] exact greedy ids, before integration row.
Kill: alpha <= alpha* on all mixes, or draft download/
licence/RSS not approved — close wave, c(k) table stands
for future models. Est: alpha measurement 3h (1.5-6h)
class D after download approval; integration 1-2d class C.
Risk: draft+target RSS, tokenizer mismatch, accept-logic
bugs silently changing ids — ids gate absolute.
Board: s427 gated chain is parent; DEAD #10. Cite:
Lemonbuds #4 (methods #1, ternary #6, qwen4 #5) + HF
T-Qwen4 card mechanism; ratios not transferred.

### P2-21 Echo/copy drafting workload gate (edit workloads only)
W3/P3 | depends P2-19 | owner decode.
Files: archive/perf-copy-acceptance/ s426 (longest-match
NO-GO vs old c(N)), s427.
Steps: reprice copy-continuation acceptance against new
c(7)/c(15): echo rounds draft long spans (k up to 15-63,
T=k+1 verify, pad rungs favour k=15 T16 exact). Workload:
edit/rewrite prompts where output copies source; measure
accepted span distribution, not pooled alpha. North-star
fresh-text decode unaffected — label any win workload-only,
never vs ggml fresh decode.
H: edit-mix E[tok/round] 3-8 at k=15 vs c(15) 2.6-3.8 =>
1.2-2.5x edit decode; fresh prose E~1.1-1.3 => loss, gate
must auto-disable (copy-match length threshold).
Gate: edit paired >=1.25x exact ids + fresh paired >=0.99
(auto-disable works). Kill: edit E < c(15)+0.5 — DEAD #10
copy form stays closed at new denominator too.
Est: 2h (1-4h) class A/C. Risk: workload cherry-picking —
fixed corpus pre-registered. Board: s426/s427.
Cite: Lemonbuds #5 echo (methods #1b, ternary #7 echo.h).

### P2-22 Sampled long-ctx attention (approximate, ctx>>4k only)
W3/P3 | depends P2-13 | owner attention/research.
Files: perf-attention/, DEAD #14 exact slab, #24 online.
Steps: only if a long-ctx target is stated: 4-bit key-half
weight estimate + sampled positions + heavy-hitters exact,
KL/loss gate vs exact attention, adversarial-text caveat.
At ctx<=4096 exact attention share (P2-13) does not justify
approximation risk. H: ctx8192 attention share 30-45% f32;
sampled form recovers 50-70% of it at KL cost to measure.
Gate: KL vs exact <= pre-registered bound + paired ctx8k
decode >=1.15. Kill: no stated ctx>=8k target — do not build.
Est: 1-2d class D. Risk: quality/proof story — approximate
path must be flag-only, never default, gen_sha differs by
design and labelled. Board: s598 attn partition neighbour.
Cite: Lemonbuds #8 sampled attention (methods #7, older.h).

## Wave 4 — bench truth + load path

### P2-23 Fair decode bench vs ggml (the parity claim itself)
W0/P1 | depends P2-03 | owner bench.
Files: bench-fair6/, bench-actions/, STATUS.md.
Steps: current claims mix machines: Xeon vnni/ggml dec
1.097, EPYC 0.6512 forced / auto-portable unknown vs ggml,
VM contended absolutes unquotable. One fair protocol:
same prompt/gen (pp128/gen128 + gen512), t1 and t2, auto
mode only (shipped default), CPU model + dispatch choice +
RSS printed per run, paired interleaved vs ggml same
session, >=7 rounds, median + range. Report per machine
class, never pooled.
H: Xeon auto/ggml dec 1.05-1.15, EPYC auto/ggml 0.78-0.88
(portable decode = decode2-class vs ggml), VM quiet
auto/ggml 0.95-1.10 [all t1]. Why: fair6 kvauto/ggml dec
0.773 [VM t1] x auto/off 1.22 = 0.94 modelled VM.
Gate: table in STATUS with labels; north-star claim wording
matches worst labelled class, not best. Kill: none.
Est: 90m (45-180m) class A. Risk: Actions CPU lottery —
run until both classes sampled or label single-class.
Board: s648 pp128 fair7, s649 decode2 fair ggml2, s640/
s641 pp quiet — claim s648/s649, extend protocol.
Cite: Lemonbuds #18 bench discipline (already adopted).

### P2-24 Load-time dispatch bench cost + cold decode
W2/P3 | depends P2-03 | owner loader/decode.
Files: engine.rt vnni_bench_decode call sites, load banner.
Steps: auto bench_s=0.085 [VM t1] today; per-class bench
(P2-03) budget <=0.5s; first-token latency = load + prefill
+ dispatch; TU create validation scan + transpose is load
dominant (vnni_s). Forms: parallel TU create (load_threads,
s416 H6 failed on quota VM, helps unquota'd), SIMD transpose,
skip validation rescan where loader already range-checked
(boundary checks are trust surface — keep, parallelise).
H: load auto 2.2-2.6s contended VM -> 1.4-1.8s with parallel
create on unquota'd [Actions t1]; decode speed unchanged.
Gate: paired load >=1.25x Actions, gen_sha identical,
boundary reject tests pass. Kill: <1.1x — load is not decode
north star, park. Est: 2h (1-4h) class C.
Risk: weakening boundary checks for speed — forbidden.
Board: s589 origdrop load parallel, s594 load t3, s645
loadmode idle2, s653 parallel load2. Cite: none.

### P2-25 Decode regression harness (protect the lever gains)
W1/P2 | depends P2-02 or P2-05 landing | owner bench/CI.
Files: engine-v20-vnni/check.py, gates.txt, CI workflow.
Steps: A/A noise floor per machine class; paired decode
gate in CI (Actions) with dispatch-choice assertion (Xeon
expect vnni, EPYC expect portable-or-256), gen_sha all five
modes, RSS ceiling per mode, fallback-share assertion
(P2-04). Prevents silent dispatch flips from runner changes.
H: A/A paired median 0.99-1.01, range width <6% [Actions t1]
at gen128 x7 rounds. Gate: harness catches injected 5%
slowdown in test. Kill: CI noise range >10% — gate on
gen_sha/dispatch/RSS only, speed stays manual paired.
Est: 90m (45-180m) class A/C. Risk: flaky CI blocking
merges — median-of-rounds + retry-once policy.
Board: s620/s621 exact asserts, s632 greedy diff prompts2.
Cite: Lemonbuds #18 synthetic checksum discipline.

## Decision tree (if profile/dispatch surprises)

- P2-01 glue+prep >=0.05 step -> P2-02+P2-06 first, expect
  decode 1.22->1.28-1.34x vs off [VM t1]; P2-05 second.
- P2-01 glue <0.02 and matvec share >78% of VNNI step ->
  model share was wrong, c_matvec in-engine >0.69 (cache
  state across 197 tensors vs shard bench): P2-05+P2-10+
  P2-09 (stream form) first; re-price s329 as shard-only.
- P2-01 head share >32% -> P2-08 jumps Wave 1 P0; check
  head dispatch class separately (Q6 byte inflation worst).
- P2-01 non-matvec >22% -> P2-11/P2-12/P2-13 before kernel
  work; VNNI made Amdahl the lever.
- P2-03 EPYC classes split (some TU, some portable) ->
  hybrid is the design, P2-15 partial-drop RSS becomes P1;
  P2-07 256 still priced for the portable classes.
- P2-03 EPYC all-portable with >10% margins -> P2-07 is the
  only EPYC decode lever; if P2-07 kills, EPYC decode =
  portable roadmap (P2-17, decode2 successors) and north-star
  wording must carry the machine-class split (P2-23).
- P2-05 micro >0.98 (latency not binding) -> kernel is
  throughput/stream bound: P2-09 bytes + P2-14 threads +
  P2-19/20 speculation are the remaining multipliers;
  close ILP form in DEAD-ENDS.
- P2-19 c(3)>2.6 -> speculation dead at this denominator,
  no draft download ask; c(3)<=1.9 -> P2-20 alpha gate is
  the largest single decode multiplier, escalate to Jo with
  alpha* table + download/RSS/licence specifics.
- P2-13 f16 ctx4096 >=1.10 -> auto threshold reprice +
  K-head hybrid quality gate; <1.00 -> long-ctx decode is
  attention-stream bound, P2-22 only with stated target.

## Sequencing summary

Wave 0 (parallel, ~half day): P2-01, P2-03, P2-04, P2-19,
P2-23. Wave 1 (on P2-01 verdict): P2-02, P2-05, P2-06,
P2-08, P2-10, P2-11, P2-25. Wave 2: P2-07, P2-12, P2-13,
P2-14, P2-15, P2-17, P2-24. Wave 3 (gated): P2-16, P2-18,
P2-20, P2-21, P2-22. Total 25 tasks; board todo 92 means
claim/extend mapped rows first (s585, s590, s593, s609,
s420, s427, s648/s649, s284) and add new rows only for
P2-01/02/05/06/19/23-class work with no existing row.
Every landed form: evidence dir + hypotheses checked +
DEAD-ENDS update on nulls (rule 13 archive discipline);
promotion of any candidate engine remains Jo's call.
