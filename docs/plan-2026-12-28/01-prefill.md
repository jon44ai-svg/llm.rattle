# Lane 1 — Prefill next lever post-VNNI (planning only, 2026-12-28)

Scope: profile-first plan for prefill after shipped `engine-v20-vnni`
(foreign-C VNNI, UNPROVED, Jo-approved; rollback
`engine-v19-kvauto-decode2`). Base read: worktree
`~/workspace/llm.rattle-plan-20261228` @ `adbfb77`:
`engine-v20-vnni/vnni_prefill.{c,h}` (257+44 lines), prefill path of
`engine.rt` (chunk loop ~L8059+, `matmat_any` ~L6085,
`quantize_repack`/`transpose_rt` ~L2009/2120), `docs/CPU-LLMS-IDEAS.md`
(s453), `docs/PREFILL-INTEGRATION.md` (s382), `docs/DEAD-ENDS.md`
(30 entries), open board (570 done / 92 todo / 1 doing s284 / 6 blocked).
No code changed, no bench run in this lane. Every experiment below
pre-registers hypothesis before running (CLAUDE rule 12), benches
paired/interleaved with machine+threads label, and archives rather
than forks (rule 13). Queue is at 92 todo, far above the ≤10 refill
trigger: these are proposed rows to dedupe/merge, not a refill.
Qwen4 35B GGUF (4 quants) download is authorized; Qwen3.5/3.8 are not.
Lemonbuds inspiration: https://huggingface.co/Lemonbuds/T-Qwen4-35B-A3B-CPU-LLMs
and https://github.com/Lemonbuds/CPU-llms (Apache-2.0). Ideas are
reimplemented with citation; no code copied without a NOTICE plan
(Apache-2.0 §4: licence text, retained notices, changed-file marks,
reproduced NOTICE attributions — see s453 Attribution). Upstream
numbers never transfer as local predictions.

## 1. Where prefill time plausibly is now — share arithmetic first

### 1.1 The Amdahl flip: VNNI moved the bottleneck out of the dot loop

Pre-VNNI model (s410, cited s453): matmat ≈79.9% of prefill,
[VM t1] fair6 kvauto/ggml pp 0.5382 / dec 0.7734.
Post-VNNI paired evidence: [GH Actions t1] vnni vs kvauto
pp **2.2151×** / dec 0.9854× (Intel Xeon rerun 52248069045);
vnni/ggml pp 0.6686 / dec 1.097 on that runner vs pp 0.8584 /
dec 0.6512 on EPYC run 52243628725 — runner variance is large, so
only the paired-vs-kvauto ratio is quotable, and cross-machine
ggml ratios must never be averaged into a claim.

Assume non-matmat time unchanged and pre-VNNI matmat share 79.9%.
Total time ratio 1/2.2151 = 0.4515 = 0.201 + 0.799/x ⇒ matmat
component speedup x ≈ **3.19×**, and post-VNNI shares become
matmat ≈0.799/3.19/0.4515 ≈ **55%**, everything else ≈**45%**
(was 20%). Sensitivity: if true pre share was 70% ⇒ post matmat
42%; if 85% ⇒ 64%. Caveats: s410 share is modelled [VM], the
2.2151× is [GH Actions Xeon t1]; chunk/quant/attention shares
differ by machine. Direction is robust across the whole range:
**the next lever is as likely in the 36–58% non-dot residue as in
the dot loop**, and any plan that only tunes `vpdpbusd` scheduling
caps out at 1/(1−0.55+0.55/1.2) ≈ 1.10× pp even for a 1.2× kernel
win, while halving the residue would give ≈1.29×. Profile first
(P1-01) is therefore not ceremony; it decides which half of this
plan is real.

What pp gain is even available per component (post-VNNI share s,
component speedup k ⇒ pp multiplier 1/(1−s+s/k); priors to be
replaced by P1-01 measurements, pp128 t1):

| Component | Prior share | k=1.5 | k=2 | k=∞ (delete) |
|---|---|---|---|---|
| VNNI dot+epilogue in TU | 45–60% | 1.18–1.25 | 1.29–1.43 | 1.8–2.5 |
| Act layout round-trip (quantize_repack scatter + ActsT→qs scalar transpose + alloc/zero) | 5–15% | 1.02–1.05 | 1.03–1.08 | 1.05–1.18 |
| Output transpose/resid (`transpose_rt`/`resid_add_rt` 8×8) | 4–10% | 1.01–1.03 | 1.02–1.05 | 1.04–1.11 |
| Attention (pp128; grows ~linearly in ctx per token) | 3–8% | 1.01–1.03 | 1.02–1.04 | 1.03–1.09 |
| Norm/RoPE/KV-write/SiLU/embed/logits-last | 3–8% | 1.01–1.03 | 1.02–1.04 | 1.03–1.09 |
| Scalar bsum recompute inside TU | 1–5% | 1.003–1.02 | 1.005–1.03 | 1.01–1.05 |

Shares overlap (bsum is inside TU time; layout feeds TU), so rows
do not sum; P1-01 must produce a non-overlapping partition.

### 1.2 Code-reading findings that set the priors (verify, don't trust)

1. **Act-layout round-trip, repeated per tensor.** `quantize_repack`
   writes column-major `ActsT.qs[col*T+t]` with a scalar scatter
   (`at.qs[(b*256+i)*t_count+t] = tmp.qs[i]`, i=0..255), plus
   bsums/d. Then `matmat_any` VNNI branch scalar-untransposes back
   to token-major `qs[T][cols]`/`ad[T][blocks]` — allocating two
   fresh `vec![0; …]` (zero-filled) on **every call**. Q/K/V share
   one ActsT but each re-transposes and re-allocates; gate/up same.
   Per layer at chunk 128 (shapes h=1024, q_out=2048, kv_out=1024,
   ffn=3072 — verify from GGUF metadata in P1-01): transposed
   elements ≈ (3+2)·128·1024 + 128·2048 (wo) + 128·3072 (down)
   ≈ 1.31M i8 scalar copies + equal zero-fill, ×28 layers ≈ 37M
   copies + 37M zero-writes per pp128, before any dot product.
   This is exactly Lemonbuds rank-1 territory (data-movement diet,
   ternary #4) but in a form s453 could not see pre-integration.
   Neighbouring dead ends do not close it: #17 fused quant_repack
   standalone (3.51% share, modelled ×1.010–1.012, reopen: bundled
   movement or larger measured share — post-VNNI share is larger
   by construction), #27 direct strided q8 quantize (stride-T byte
   stores 1.93×; surviving form = tiled transpose / avoid scatter).
2. **bsums recomputed scalarly inside the TU, though already known.**
   `LANE(B)` recomputes `bsum[B][64][16]` with scalar adds
   (B·blocks·256 adds per lane call; T·cols adds per matmat) even
   though `ActsT.bsums` already holds them from quantize. Q/K/V and
   gate/up each recompute identical bsums. Passing bsums through
   the ABI deletes this and the ad transpose in one move.
3. **Register pressure at B=16.** Live zmm in inner loop:
   `acc[B]` + `S[B]` + `M[B]` + `accf[B]` = 4B. B=16 ⇒ 64 zmm
   live vs 32 architectural ⇒ compiler must spill/reload S/M/accf
   around the j-loop; B=8 ⇒ 32, borderline; B=4 ⇒ 16, comfortable.
   Q6 has no M (3B live: B=16 ⇒ 48, still spilling). The shipped
   greedy decomposition always prefers B=16 for T≥16, yet B=8/B=4
   with 2×/4× weight re-reads (weights may sit in L2 at these
   shapes: e.g. gate 3072×1024 u8 = 3MB) could win if spills cost
   more than re-reads. Nobody has measured B in the integrated TU
   (s380 B=16 3.175× was dot-loop-only, unpack/epilogue excluded).
   Also `bsum[16][64][16]` int stack array = 64KB at B=16 — stack
   traffic/L1 eviction per lane call.
4. **Broadcast + epilogue instruction mix.** Per gc step: 1 zmm
   weight load + B×(`memcpy` 4B act load + `_mm512_set1_epi32`
   broadcast + `vpdpbusd`). Broadcasts compete for load/shuffle
   ports; act quadruples are reloaded for every row-group g
   (rows/16 times). Per j: scale/min cvt + B× mullo (+B× set1+sub
   for Q6 centering). Per blk epilogue: B×(cvt S, cvt M, muls,
   set1 ad); Q4 reloads `dmin` vector inside the b-loop (check
   disassembly for hoisting). Multi-accumulator ILP (Lemonbuds
   rank 3) is nominally present (independent acc[b]) but spill
   traffic may serialize it in practice.
5. **Output scatter + transpose.** TU epilogue stores `accf[b]`
   to `tmp[16]` then scalar-scatters `out[(g*16+lane)*T+tb+b]`
   (stride-T f32 stores, 16 per b). Engine then `transpose_rt`
   (8×8 SIMD tiles) converts `[rows][T]`→`[t][rows]` for
   norms/RoPE/attention/SiLU, or `resid_add_rt` for wo/down.
   Output volume per layer chunk128 ≈ 11264 rows·128·4B ≈ 5.8MB
   read+write in transpose, ×28 ≈ 161MB each way per pp128 —
   vs ~648MB unpacked-u8 weight stream (TU bytes 648,509,440)
   read once per chunk. Position-major epilogue (write
   `[t][rows]` directly from TU, Lemonbuds ternary #4) deletes
   the transpose pass but makes TU stores stride-rows; NT/streaming
   stores only help if dst is not re-read soon — here dst *is*
   re-read immediately (norm/attention/SiLU), so NT is suspect
   at chunk128 and plausible only for gate/up→SiLU streaming or
   large chunk. Dead ends: #13 row-major epilogue (scalar hsum
   form — different), #16 resid/transpose blocking rb64/rb128
   (reopen: quiet profile resid share >~3% — plausible post-VNNI),
   #22 epilogue reassociation (reopen: epilogue share ≫1%).
6. **Chunk shape.** Default chunk 128 (orig-drop 64), t_count
   rounded to multiple of 32, tail pad lanes computed by portable
   path semantics but VNNI TU receives full t_count incl. zero pad
   tokens. pp128 = one chunk; pp512 = 4 chunks, weights re-streamed
   4×; attention cost per token grows with position. Chunk 256/512
   (not currently offered; `--chunk 32|64|128`) amortizes weight
   stream over more tokens but grows act/out buffers (out_c
   max_rows·chunk f32; gate_c/act_c chunk·ffn) past L2 and delays
   nothing else (prefill is not latency-bound per chunk). ggml
   typically uses large ubatch; this asymmetry may explain part of
   pp512 gap (s411 pp512 0.5227 pre-VNNI [VM t1]).
7. **Q6 vs Q4 asymmetry.** Q6: J=16, C=4, scale-only epilogue but
   centering sub+set1 per (j,b); Q4: J=8, C=8, S and M both.
   Per blk per b: dpbusd 64 either way; mullo Q4 16 vs Q6 16;
   Q6 extra 16 sub + 16 broadcast of `32*bsum`. Which tensors are
   Q6 in Q4_K_M (typically down + attn_v + embed/logits tied) must
   be enumerated per-shape in P1-01; if down (3072→1024) is Q6 it
   is the single largest matmat and its epilogue form matters most.
   Unpack cost is already paid at load (repack); s392–s394 priced
   unpack 0.4–0.6% — not a lever in TU form. Tuple/unpack-free
   kernels (Lemonbuds rank 2, methods #4) survive only as
   VNNI/maddubs-class forms; portable forms dead (#7 slim Q6,
   #18 portable decode, #21 wide portable row-tile).
8. **Attention share.** Causal prefill attention flops ≈
   layers·nq·d·T²/2·2 vs matmat ≈ 2·params·T. At T=128 attention
   is small; at T=1024 (single chunk if chunk grows, or ctx1024
   accumulated) it is ~8× larger share. s419 slab reuse dead
   (#14, 0.70–0.81×; reopen = documented-order broadcast-GEMM,
   K transposed, vectorized over positions). pp1024 fair bench
   row s641 exists; profile must split attn at 128/512/1024
   before any attn kernel row is justified.
9. **Logits/embed prefill.** Logits only at last prompt token
   (already minimal); embed is per-token row dequant from TU
   layout. Both ~0% at pp128 unless score mode. The only risk is
   a hidden full-vocab pass or embed scalar path — verify in
   profile, then close. Glance prune dead (#15).
10. **ISA width dispatch.** TU requires AVX512F/BW/VL/VNNI (EVEX
    zmm). Machines without it fall back portable (pp ~0.54× ggml
    territory). AVX-VNNI (VEX, 256-bit, Alder Lake+/Zen5?) and
    AVX512-VBMI (permutexvar byte shuffle — could replace
    broadcasts or enable tuple lookup), AMX (Sapphire Rapids+,
    int8 tiles — Lemonbuds' Xeon-AMX context, ternary #4) are
    dispatch tiers, each needing measured per-machine selection
    (s133 lesson, dead #12 widest-first decode). VM/Actions CPU
    flags must be inventoried before promising any tier.

## 2. Task list

Conventions: wave W0 profile → W1 movement → W2 kernel → W3
shape/attention → W4 ISA/model. Estimate = median minutes
[p10–p90], class ∈ {profile, micro, engine, bench, design}.
Gate shorthand: BIT = bit-identical gen_sha `6f9867799d6f` (f32)
+ `4a9dee8c4031` (f16 auto) + QA ids + `--vnni off` unchanged;
PAIRED = interleaved AB/BA ≥7 rounds, median ratio, labelled
[VM t1] or [GH Actions t1] (never mixed). Owner lane 1 unless
handed off. Board mapping: reuse/extend/new/dup vs open rows.

### W0 — Profile before touching anything

**P1-01 Post-VNNI prefill profile partition.** W0/P0, depends: none.
Files: new `archive/perf-prefill-profile-v20/` (README+scripts),
instrumentation behind env flag in a copy of engine-v20-vnni or
perf counters (no shipped-engine change). Steps: (a) inventory
CPU flags/cache sizes on VM + Actions runners; enumerate per-tensor
type/shape (Q4/Q6 map) from GGUF metadata; (b) per-phase timers:
quantize_repack, ActsT→qs transpose+alloc, TU matmat (split
bsum/epilogue if feasible via TU-internal counters in a bench
harness), transpose_rt/resid, norm/RoPE/KV, attention, SiLU,
embed, logits-last; (c) pp128/512/1024, chunk 32/64/128, t1,
--vnni auto vs off, paired; (d) disassembly audit of lane16/lane8
(spill counts, dmin hoist, broadcast forms). Hypothesis:
[VM t1] pp128 non-TU residue 35–55% of prefill, act-layout
round-trip ≥5%, transpose/resid ≥4%, attention ≤8% at pp128 and
≥15% at pp1024 — because §1.1 Amdahl arithmetic. Gate: partition
sums to 95–105% of wall; A/A paired ratio in 0.98–1.02. Kill:
none (measurement); if residue <20%, W1 collapses into W2 (see
decision tree). Est 60 [35–110], profile. Board: extends s648
(pp128 fair7), s640/s641 (pp256/1024 fair) — run those benches as
the ggml denominator in same sessions. Lemonbuds: rank-1 gate
(profile first, s453).

**P1-02 TU micro-harness: B-tile and shape sweep.** W0/P0, dep P1-01
(flags/shapes). Files: `vnni-prefill/` harness extended or new
`archive/perf-vnni-tile/`. Steps: bench lane B∈{1,2,4,8,16} ×
real shapes (2048×1024, 1024×1024, 3072×1024, 1024×3072,
151936×1024 logits shape) × Q4/Q6, T∈{32,64,128,512}, resident
and streaming weight regimes, exact vs scalar oracle. Hypothesis:
[VM t1] B=8 ≥ B=16 by 1.03–1.20× on Q4 shapes (spill relief beats
2× weight re-read from L2), B=4 within 0.9–1.05× of B=8; Q6 gap
smaller (3B live). Gate: paired micro ≥1.03 to change dispatch;
BIT at engine level after. Kill: B=16 best by ≥1.03 everywhere ⇒
close tile row, keep greedy. Est 75 [45–140], micro. Board: extends
s561 (Q6 tile R8 quiet — that was portable; this is TU B), s597
(prefill tile partition, threading lane — coordinate, don't dup).
Lemonbuds: rank 3 (multi-acc ILP) audit form.

### W1 — Data-movement diet (Lemonbuds rank 1, local form)

**P1-03 Quantize once, token-major, share across QKV/gate-up; delete
ActsT round-trip on VNNI path.** W1/P0, dep P1-01 (share ≥3% gate).
Files: `engine-v20-vnni/engine.rt` (`quantize_repack`, `matmat_any`,
chunk loop), `vnni_prefill.h` ABI (add bsums ptr or packed act
struct), `check.py`. Steps: (a) new quantize path writing
qs[T][cols]+ad[T][blocks]+bsums[T][blocks][16] directly
(token-major, SIMD quantize_block unchanged ⇒ identical acts);
(b) scratch buffers allocated once per chunk, reused; (c) Q/K/V
and gate/up pass same act buffers; (d) portable fallback keeps
ActsT (dual layout only when TU absent — measure RSS/code cost);
(e) TU consumes bsums, scalar bsum recompute deleted (P1-04 may
land first as ABI-only step). Hypothesis: [VM t1] pp128 paired
1.06–1.18× vs current auto, pp512 1.04–1.14× — deletes ~37M
scalar copies + zero-fill + bsum recompute per pp128 (§1.2.1–2).
Gate: BIT + PAIRED pp128 ≥1.04 and pp512 ≥1.03 [VM t1], confirm
[GH Actions t1] paired vs kvauto does not regress. Kill: profile
share <3% or paired <1.02 ⇒ archive, keep ActsT. Est 150
[90–260], engine. Risk: dual-layout maintenance; tail pad tokens
must stay zero-acts exactly as now. Board: new (extends s587 simd
quant fused candidate, s599 quant partition — different mechanism;
s605 norm quant guard is correctness). Lemonbuds: ternary #4
(inputs/sums cache-bypassing, position-major) reimplemented;
dead #17 reopen condition = bundled movement + larger share, met
only if P1-01 shows it; dead #27 avoided (no stride-T stores).

**P1-04 Pass bsums through TU ABI (standalone slice of P1-03).**
W1/P1, dep none (can precede P1-03). Files: `vnni_prefill.{c,h}`,
`engine.rt` matmat_any (transpose bsums from ActsT, still scalar
but 16× fewer elements than qs). Steps: ABI v2 with optional
bsums ptr (NULL ⇒ recompute, keeps harness compat); exactness
tests incl. adversarial bsums. Hypothesis: [VM t1] pp128 paired
1.01–1.05×. Gate: BIT + PAIRED ≥1.015. Kill: <1.01 ⇒ fold into
P1-03 only. Est 60 [35–110], engine. Board: new. Lemonbuds: none
(local ABI hygiene).

**P1-05 Position-major TU epilogue: write [t][rows] directly,
delete transpose_rt for q/k/v/gate/up.** W1/P1, dep P1-01
(transpose share), P1-02 (B choice). Files: `vnni_prefill.{c,h}`
(new entry or out-layout flag), `engine.rt` chunk loop.
Steps: (a) micro first: epilogue variants — current scatter+
transpose8, direct stride-rows stores, 16×B register transpose
then contiguous stores per token, NT stores (`_mm512_stream_ps`)
per variant; (b) engine integration only for micro winner;
resid path (wo/down) as separate variant with add. Hypothesis:
[VM t1] micro epilogue+transpose 1.3–2.0× faster; pp128 paired
1.03–1.09× if transpose share 4–10%. NT variant predicted ≤1.0×
at chunk128 (dst re-read immediately) and ≥1.0 only gate/up at
chunk≥256 — test, don't assume. Gate: BIT + PAIRED pp128 ≥1.03.
Kill: micro <1.15× or pp <1.02 ⇒ close, cite dead #16/#22 shares.
Est 180 [110–320], micro+engine. Risk: stride-rows stores thrash
cache sets when rows·4B is power-of-two multiple (1024/2048/3072
rows ⇒ 4KB/8KB/12KB stride) — include swizzled/padded dst variant.
Board: extends s603 resid fsimd quiet, s569 transpose rb512 quiet
(portable-era rows; re-scope to TU epilogue or close as dup).
Lemonbuds: ternary #4 position-major past caches, reimplemented;
dead #13 not reopened (no scalar hsum), #16 reopen via share.

**P1-06 Gate+up co-location in TU: one pass, SiLU product only to
memory.** W1/P2, dep P1-03, P1-05. Files: `vnni_prefill.{c,h}`
(paired-matmat entry), `engine.rt` FFN block. Steps: interleaved
gate/up row-groups sharing act broadcasts; epilogue computes
silu(gate)·up in registers, writes act_c only; exactness: SiLU
exp must match engine f32 expression bit-for-bit or gate becomes
KL/gen-id (prefer BIT: replicate `g/(1+expf(-g))` with same libm
call order — verify TU vs Rattle exp identical, else keep SiLU
engine-side and only co-locate dots). Hypothesis: [VM t1] pp128
paired 1.02–1.07× (halves act broadcast loads for FFN, deletes
one transpose + gate_c round-trip ≈ 3072·128·4B·28 ≈ 44MB each
way). Gate: BIT (or KL mean ≤ existing s430 baseline + gen-id
agreement if exp differs — Jo decision) + PAIRED ≥1.03. Kill:
exp mismatch + KL not approved, or paired <1.02. Est 210
[130–380], engine. Board: extends s601 gateup pairj quiet, s602
swiglu dfact quiet; dead #2 fused gate+up reopen = profile share
≫0.03% in TU form (act-broadcast sharing is new mechanism), dead
#3 fused SwiGLU+quantize not reopened (quantize stays separate).
Lemonbuds: ternary #4 gate+up co-located, only products reach
memory — direct citation, reimplemented.

**P1-07 QKV co-location (same mechanism, smaller).** W1/P3, dep
P1-06 pattern. Files as P1-06. Hypothesis: [VM t1] pp128 paired
1.005–1.03× (q 2048 + k/v 1024+1024 rows share h=1024 acts).
Gate: BIT + PAIRED ≥1.015, else bundle-only. Kill: <1.01.
Est 120 [70–220], engine. Board: new; dead #1 fused QKV reopen =
TU act-sharing form + measured share. Lemonbuds: ternary #4 by
analogy.

**P1-08 Skip writer-only work / last-chunk and score-mode audit.**
W1/P3, dep P1-01. Files: `engine.rt` chunk loop. Steps: verify no
logits except last token, no KV write duplication, no norm/SiLU
on pad lanes beyond t_count rounding (pad waste at pp129–160
etc.), embed only real tokens. Hypothesis: [VM t1] pp128 paired
1.00–1.01× (already minimal); tail-shape pp129 paired 1.02–1.06×
if pad lanes run full matmat. Gate: BIT + paired on tail shapes.
Kill: audit clean ⇒ close with evidence. Est 45 [25–90], engine.
Board: new. Lemonbuds: ternary #4 skip writer-only work far from
prompt end (adapted: pad/tail form).

### W2 — Kernel inner loop (ILP, epilogue, tails)

**P1-09 B-tile dispatch table per shape/type/machine.** W2/P0, dep
P1-02. Files: `vnni_prefill.c` (dispatch), `engine.rt` autotune
cache (s279 pattern, measured per machine, regime-split prefill≠
decode). Steps: replace greedy B16-first with measured table
keyed (type, rows, cols, T bucket); include B=32 as two B=16
halves sharing broadcasts only if P1-10 shows headroom — naive
LANE(32) predicted spill disaster (128 zmm live), do not build
without micro evidence. Hypothesis: [VM t1] pp128 paired
1.02–1.12× over greedy-16. Gate: BIT + PAIRED ≥1.03 pp128 and
≥1.02 pp512; autotune overhead <0.5% pp128. Kill: P1-02 shows
B16 optimal ⇒ close. Est 90 [55–170], engine. Board: extends s597
(threading lane owns partition; this is tile size), s593 minbytes
autotune (threading). Lemonbuds: rank 3 fixed tile order
(qwen4 #8/#10) by analogy.

**P1-10 Two row-groups × B=8 sharing act broadcasts (register-tile
redesign).** W2/P1, dep P1-02 disassembly. Files: `vnni_prefill.c`
new lane form, harness. Steps: acc[2][8]+S[2][8](+M Q4) live =
48–64 zmm — still over; try 2×B4 (24–32 live) and 1×B8 with
S/M folded per-j into accf earlier (reassociation? integer S/M
exact, f32 epilogue order must stay pinned — folding per-j into
f32 changes association, BIT fails; integer fold: accumulate
S/M in i32 is already minimal). Alternative: split blk loop,
accf in memory. Micro all, keep only ≥1.05×. Hypothesis:
[VM t1] micro 1.00–1.15× vs best B; pp128 1.00–1.07×. Gate:
micro paired ≥1.05 + BIT + pp PAIRED ≥1.03. Kill: micro <1.03
⇒ close, B-dispatch (P1-09) is the answer. Est 180 [110–340],
micro. Board: new; s284 4-accumulator proved maddubs is decode/
proof lane — coordinate, this TU stays UNPROVED foreign. Lemonbuds:
rank 3 multi-accumulator ILP, operand loaded one step ahead
(ternary narrow.h) — audit current scheduling first.

**P1-11 Epilogue instruction diet: hoist d/dmin, fold ad, Q6
centering without set1.** W2/P1, dep P1-01/02. Files:
`vnni_prefill.c`. Steps: (a) confirm dmin reload in disassembly;
hoist; (b) precompute per-(b,blk) `32*bsum` broadcasts once per
j-loop instead of per (j,b) set1 — or fold centering into scale
term: S' = Σ scale_j·acc_j − 32·Σ scale_j·bsum_j, second term is
per-row-group scalar×vector precomputable per blk (exact i32,
check overflow bounds vs current form); (c) Q4: combine S/M
mullo via interleaved scale/min vectors if ports allow;
(d) cvt+mul epilogue: keep association BIT-exact (dead #22:
FMA reassociation inexact, do not retry). Hypothesis: [VM t1]
micro Q6 1.03–1.10×, Q4 1.01–1.05×; pp128 1.01–1.04×. Gate:
exact oracle + BIT + micro ≥1.03. Kill: compiler already optimal
(disasm) or micro <1.02. Est 120 [70–230], micro. Board: extends
s581 Q6 roofline stage2. Lemonbuds: rank 2 unpack-free spirit
(fewer non-dot ops), no code.

**P1-12 Act broadcast elimination: pre-broadcast act quads /
VBMI permutexvar form.** W2/P2, dep P1-01 flags, P1-02. Files:
`vnni_prefill.c`, harness. Steps: (a) pre-expand qs to
broadcast form qs_b[cols/4][16] i32 once per matmat (shared
across row-groups; cost cols/4·64B write vs rows/16 reloads) —
wins when rows large (gate/up/down/logits), loses small rows;
(b) if VBMI present: load 64 act bytes, permutexvar to broadcast
quads in-register; (c) AMX/VBMI detection only, no dispatch yet.
Hypothesis: [VM t1] micro rows≥3072 1.05–1.20×, rows≤1024
0.95–1.02×; pp128 1.02–1.06×. Gate: micro ≥1.05 on large shapes
+ BIT + pp ≥1.02. Kill: broadcast not port-bound (perf counters
in P1-01) ⇒ close. Est 150 [90–280], micro. Board: new.
Lemonbuds: methods #4 tuple forms sized to ISA lookup width
(adapted to broadcast width).

**P1-13 Tail-shape exactness+speed matrix.** W2/P2, dep P1-09.
Files: `vnni_prefill.c`, `check.py`, bench scripts. Steps: T∈
{1..17,31,32,33,63,64,65,127,128,129,255,256,257} × chunk
settings; pad-lane waste priced; min_t=4 re-measured in TU form
(T=2/3 vs portable, s396 quiet rerun owed); remainder
{3,5,6,7} pad-rung revalidated post any B change. Hypothesis:
[VM t1] pp129–160 paired 1.02–1.08× from tail-aware chunking
(split 128+tail vs pad-to-160); T<4 unchanged. Gate: BIT all T +
paired tail shapes ≥1.02. Kill: waste <1% at realistic prompts.
Est 75 [45–140], bench+engine. Board: extends s562 chunk64 vs128
pp512. Lemonbuds: none.

**P1-14 Quantize-acts cost: SIMD quantize + norm-quant fusion for
prefill.** W2/P2, dep P1-01, P1-03. Files: `engine.rt`
quantize_block/quantize_repack successor, rmsnorm_into. Steps:
(a) price quantize_block alone (amax, scale, cvt, bsums) per
shape; (b) fuse RMSNorm output directly into quantize input
(decode already has rmsnorm_quant_fused; prefill does norm→hn_c
→quantize, two passes over chunk·h f32); (c) bsums computed in
quantize SIMD (already?) vs scalar. Dead #3 warns fusion can
destroy autovectorization — micro first, in Rattle. Hypothesis:
[VM t1] pp128 paired 1.01–1.05× if quant+norm share 3–8%.
Gate: BIT (acts identical) + micro ≥1.2× component + pp ≥1.02.
Kill: share <2% or micro <1.1×. Est 150 [90–280], engine.
Board: extends s587, s605, s608 embed norm fuse. Lemonbuds:
ternary #4 inputs loaded cache-bypassing (form adapted).

### W3 — Chunk, attention, shapes

**P1-15 Chunk 256/512 (and autotuned chunk) for pp512+.** W3/P1,
dep P1-01 (pp512/1024 partition), P1-03 (act buffers scale).
Files: `engine.rt` chunk parsing/buffers, bench. Steps: allow
`--chunk 256|512`, buffer sizing audit (out_c max_rows·chunk,
gate/act chunk·ffn f32: 512·3072·4=6.3MB each — L2/L3 pressure),
attention takes larger n (causal mask correctness), KV write
unchanged; sweep chunk×pp{128,512,1024,2048}. Hypothesis:
[VM t1] pp512 paired chunk256/128 = 1.05–1.20× (weight stream
648MB read 2× vs 4×), pp1024 1.08–1.25×, pp128 1.00× by
construction. Gate: BIT + PAIRED pp512 ≥1.04; RSS delta reported.
Kill: ≤1.02 at pp512 (cache thrash eats stream saving) ⇒ keep
128, close with data. Est 120 [70–230], engine+bench. Board:
extends s562 chunk64 vs128 pp512, s641 pp1024 fair. Lemonbuds:
ternary #4 weights held in L1 / stream diet (chunk = stream
amortization form). Risk: attention O(n²) inside chunk unchanged
total, but scores buffer grows; verify cap handling.

**P1-16 Attention share + broadcast-GEMM form (only if share
justifies).** W3/P2, dep P1-01 attn share at 512/1024, P1-15.
Files: `archive/perf-attn-prefill-gemm/` micro first, then
`engine.rt` attn_prefill_simd. Steps: (a) if attn <10% at pp512
and <15% at pp1024, close without building; (b) else micro
documented-order form: K transposed [d][ctx], vectorize over
positions, exact-order accumulation per query (dead #14 reopen
form exactly; slab/pointer tweaks forbidden); (c) softmax/SiLU-
style exp pricing included. Hypothesis: [VM t1] attn component
1.2–1.6× at ctx1024, pp1024 paired 1.03–1.10×, pp128 ≤1.01×.
Gate: BIT (exact order) or KL+gen-id if order changes (Jo call)
+ pp1024 PAIRED ≥1.03. Kill: share gate fails or micro <1.15×.
Est 240 [150–450], micro+engine. Board: extends s567 attn
kvouter quiet pp512 (re-scope), s604/s607 softmax rows (decode-
leaning; dedupe). Lemonbuds: methods #7 sampled attention is
approximate/long-ctx only — explicitly not this row; rank-8 in
s453, gated on stated long-ctx target + KL.

**P1-17 KV-write + RoPE + QK-norm movement diet.** W3/P3, dep
P1-01. Files: `engine.rt` qk_norm_rope_kv. Steps: price per-token
scalar loop over chunk (nq+nkv heads × d); vectorize RoPE pairs,
fuse KV f32/f16 conversion, avoid re-reading k_c/v_c after
transpose (interacts P1-05: position-major q/k/v feeds this
directly). Hypothesis: [VM t1] pp128 paired 1.005–1.03×, pp1024
1.01–1.04×. Gate: BIT + pp ≥1.015. Kill: share <2%. Est 120
[70–230], engine. Board: extends s606 rope kv f16 fuse, s616
kvwrite f32 bundle, s617 kvread cvtph. Lemonbuds: none.

**P1-18 Embed/logits prefill audit + tied-head shape.** W3/P3, dep
P1-01. Files: `engine.rt` embed_any, last-chunk logits. Steps:
confirm embed cost pp128 (128 rows × 1024 dequant), logits
151936×1024 Q6 matvec once per prompt (not per token), score
mode exception documented; micro embed row from TU layout vs
repack. Hypothesis: [VM t1] combined <1.5% pp128, paired gain
≤1.005× — expected close-with-evidence. Gate: profile share
printed; any fix BIT + ≥1.01 pp. Kill: share <1% ⇒ close.
Est 40 [25–80], profile. Board: s155 embedding Q6 bench is
BLOCKED (Jo go-ahead) — do not unblock via this row; s609 logits
sampler fuse dedupe. Lemonbuds: glance #14 dead #15, not reopened.

**P1-19 Q6-heavy shape specialization (down/embed/logits).**
W3/P2, dep P1-01 Q6 map, P1-11. Files: `vnni_prefill.c`.
Steps: per-type B table (Q6 3B live may prefer B16 where Q4
prefers B8); Q6 scale cvt caching across b; down-shape
(1024×3072, blocks=12) blk-loop unroll. Hypothesis: [VM t1]
Q6 micro 1.03–1.12×, pp128 1.01–1.05× proportional to Q6 share.
Gate: exact + BIT + micro ≥1.04. Kill: Q6 share <15% of matmat
time. Est 105 [60–200], micro. Board: extends s561, s581, s32
Q6 asm maddubs (proved lane, coordinate). Lemonbuds: rank 2
tuple/unpack-free surviving form = VNNI-class only (s453).

**P1-20 Tuple-lookup surviving form: pair/triple index via VBMI
permutexvar (design+micro only).** W3/P4, dep P1-01 flags (VBMI?),
P1-12. Files: `archive/perf-tuple-vbmi/` design+micro. Steps:
price table-lookup dot for Q4 pairs (2 weights/byte as-is) vs
dpbusd on same shapes; only if VBMI present on a target machine
and micro ≥1.10× does it become an engine row. Hypothesis:
[VM/Actions t1] micro 0.8–1.1× vs dpbusd — likely null, cheap to
close. Gate: micro ≥1.10 exact, else archive as dead-end entry.
Kill: no VBMI on any bench machine ⇒ design note only. Est 120
[70–240], design+micro. Board: new. Lemonbuds: methods #4,
ternary #2/#5, qwen4 #13 (triple.h/duo.h/panels.h/narrow.h) —
reimplement idea, cite, no code copy; dead #7/#18/#21 portable
forms stay dead.

### W4 — ISA tiers, threading hand-off, model shapes

**P1-21 AVX-VNNI 256-bit (VEX) tier for non-AVX512 machines.**
W4/P2, dep P1-01 flag inventory. Files: `vnni_prefill.c` second
target TU section, dispatch in `engine.rt`. Steps: lane=row form
at ymm width (8 rows), B sweep, measured dispatch vs portable;
probe must distinguish AVX-VNNI from AVX512-VNNI VL (s382).
Hypothesis: on AVX-VNNI-only machine [label it], pp128 paired vs
portable 1.4–2.2×; on current VM/Actions (AVX512 present) 1.00×
by construction — value is coverage, not north-star ratio here.
Gate: BIT + paired on such a machine; no claim without the
hardware. Kill: no target machine available ⇒ park as design.
Est 240 [150–450], engine. Board: new; s179 phone bench is
separate (NEON, lane 5/other). Lemonbuds: methods #12 same bits
every processor (dispatch form). Risk: foreign-C surface grows;
each tier UNPROVED, oracle tests per tier.

**P1-22 AMX int8 tile tier (design + availability gate).** W4/P4,
dep P1-01. Files: `docs/` design note only initially. Steps:
check AMX-INT8 on Actions/VM runners (expected absent); design
tile mapping for Q4/Q6 repack (dequant-to-int8 weight tiles vs
dpbusd layout incompatibility), exactness plan. Hypothesis:
no measurable claim until hardware exists; design predicts
micro 1.5–3× dpbusd at large T on AMX Xeon (upstream ternary #4
context, not a local prediction). Gate: hardware + micro ≥1.3×
before engine work. Kill: no AMX access in planning horizon ⇒
park. Est 90 [55–170], design. Board: new. Lemonbuds: ternary #4
Xeon-AMX, qwen4 README; Apple AMX knowledge MIT corsix/amx via
NOTICE — citation only.

**P1-23 Threading interaction hand-off (lane 5 owns).** W4/P1,
dep P1-01, P1-03, P1-09. Files: hand-off note in profile dir.
Content: TU matmat is single-threaded per call; partition unit
candidates = row-groups g (disjoint out rows, shared acts —
false-sharing at out row boundaries), token blocks B (weight
re-stream per thread), tensors QKV/gate-up (parallel calls,
shared acts read-only). Prefill t2+ scaling unknown post-VNNI;
act-layout fix (P1-03) changes shared-read pattern. This lane
supplies shapes/shares; lane 5 designs pool/dispatch. Hypothesis
(for lane 5 to test): [VM t2] row-group partition pp512 paired
vs t1 1.5–1.9× if bandwidth allows. Gate: lane 5's. Est 30
[20–60], design (this lane). Board: s591 t2 prefill quiet, s597
tile partition, s599 quant partition — all lane 5, dedupe there.
Lemonbuds: methods #8 stages without barriers (s453 rank 9;
dead #11 dispatch-count form stays dead).

**P1-24 Qwen4 35B-A3B prefill shape readiness (authorized
download).** W4/P3, dep s442 download/validate, loader lane.
Files: profile harness shapes only. Steps: from GGUF metadata
(after s442 sha256/header check) enumerate MoE expert shapes,
active params/token, prefill matmat shape mix; synthetic-shape
checksum harness (s453 rank 18 transfer) before integration;
expert-shelf design (methods #13) is memory lane, not prefill
speed. Hypothesis: prefill TU B-dispatch transfers if expert
rows/cols %16/%256 hold; else fallback share quantified.
Gate: shape table + fallback-share model; no speed claim vs
ggml until same-model paired bench exists. Kill: loader not
ready ⇒ park. Est 75 [45–150], design. Board: extends s442,
s659 Qwen4 loader2; Qwen3.5/3.8 downloads NOT authorized
(s654/s657/s658 stay loader-spec only). Lemonbuds: qwen4 README,
methods #13 expert shelf (design citation); HF model card
https://huggingface.co/Lemonbuds/T-Qwen4-35B-A3B-CPU-LLMs for
shape context, weights licence is maker's.

**P1-25 Prefill bench protocol hardening (denominators).** W4/P1,
dep P1-01. Files: `bench-fair6/` successor scripts, docs. Steps:
paired interleaved vnni-vs-kvauto and vnni-vs-ggml same-session
pp128/512/1024, t1 (t2+ lane 5), chunk recorded, runner CPU
model/flags printed, A/A control each session; pp512/1024 ggml
denominators refreshed post-VNNI (pre-VNNI 0.5227 is stale).
Hypothesis: [GH Actions t1] pp512 vnni/ggml differs from pp128
ratio by ≥0.05 (chunk/attention mix). Gate: protocol doc +
one full session archived. Kill: none. Est 90 [55–170], bench.
Board: extends s640/s641/s648. Lemonbuds: rank 18 bench
discipline (interleaved same-minutes A/B).

**P1-26 RSS/load interaction: drop portable repack when TU covers
prefill+embed.** W4/P3, dep P1-03/P1-05 (TU becomes sole prefill
path), memory lane coordination. Files: `engine.rt` load path.
Steps: portable repack store 457,668,608 B coexists with TU
648,509,440 B (RSS ~1.11GB auto vs ~0.47GB off); if VNNI path
covers all prefill shapes + embed, portable store droppable on
VNNI machines (fallback shapes enumerated). Hypothesis: RSS
−0.40–0.46GB, pp128 paired 0.99–1.03× (cache/TLB), load_s down.
Gate: BIT + RSS measured + pp PAIRED ≥0.99. Kill: fallback shape
needs portable in hot path. Est 120 [70–230], engine. Board:
new (memory lane may own; dedupe). Lemonbuds: none.

**P1-27 Numerical-contract guard for any epilogue change.**
W4/P2, dep any of P1-05/06/10/11. Files: `check.py`, oracle
tests in `vnni-prefill/`. Steps: property tests vs scalar oracle
(adversarial scales/bsums, overflow bounds i32 S/M), gen_sha
f32/f16, QA ids, score byte-identical, `--vnni off` identical,
KL harness (s430) only if BIT intentionally relaxed by Jo.
Hypothesis: BIT preserved for all W1/W2 rows except possibly
P1-06 exp. Gate: all pass in CI. Kill: any BIT break without Jo
decision ⇒ revert slice. Est 60 [35–120], bench/correctness.
Board: extends s620/s621 exact asserts. Lemonbuds: methods #12
same-bits checksum practice.

**P1-28 Dead-end registry + idea-log update on completion.**
W4/P4, dep each landed/killed row. Files: `docs/DEAD-ENDS.md`,
`docs/CPU-LLMS-IDEAS.md` status marks. Steps: append nulls with
reopen conditions, mark s453 ranks 1–3 DONE/DEAD per evidence,
cite Lemonbuds files per experiment dir. Est 30 [20–60], design.
Board: new. Lemonbuds: attribution maintenance.

## 3. Top-5 next-lever candidates (expected pp multiplier, pp128 t1 unless noted)

| Rank | Lever (tasks) | Expected pp × | Uncertainty driver |
|---|---|---|---|
| 1 | Act-layout round-trip deletion + bsums ABI + shared QKV/gate-up acts (P1-03+P1-04) | **1.06–1.18** | P1-01 share; scalar-copy cost per machine |
| 2 | B-tile dispatch / register-tile fix (P1-02+P1-09, maybe P1-10) | **1.02–1.12** | spill cost vs L2 weight re-read; Q4 vs Q6 |
| 3 | Position-major epilogue, delete transpose (P1-05, then P1-06 gate+up) | **1.03–1.09** (1.05–1.16 with P1-06) | transpose share; stride-store cache sets; exp BIT |
| 4 | Chunk 256/512 for pp512+ (P1-15) | **1.05–1.20 at pp512**, 1.00 pp128 | buffer cache pressure; attn buffer growth |
| 5 | Epilogue/broadcast diet (P1-11+P1-12) | **1.02–1.07** | port-bound vs latency-bound inner loop |

Combined W1+W2 (multiplicative, overlapping shares discounted):
pp128 plausibly **1.15–1.40×** over current vnni, which against
the [GH Actions Xeon t1] vnni/ggml pp 0.6686 would land ~0.77–0.94
on that runner — still not obviously >ggml; chunk+threading
(lane 5) and pp512 denominators decide the north-star claim.
Do not quote that projection as a prediction: runner variance
(0.6686 Xeon vs 0.8584 EPYC) exceeds several levers combined.

**Single lever first: P1-01 profile, then P1-03 (with P1-04 as its
first slice).** Why: §1.1 arithmetic says residue is 36–58% of
prefill; §1.2.1 shows a concrete, repeated, scalar, allocating
copy on every matmat call that no dead end closes in this form;
it is BIT-safe by construction (acts identical, only layout
changes), it unblocks P1-05/06/15/23 (all consume token-major
acts), and its kill gate is cheap (profile share <3% ⇒ stop).
Kernel tile work (rank 2) is the parallel micro track: P1-02
needs no engine change and can run same-day.

## 4. Decision tree if profile contradicts priors

- Residue <20% (matmat still >80%): cancel P1-05/06/17 as
  standalone rows; promote P1-10/P1-12/P1-19; B-dispatch and
  broadcast elimination become the lever; re-examine s410 share
  model error and record it.
- Act-layout share <3% but transpose/resid >8%: swap ranks 1↔3;
  P1-05 first, P1-03 reduced to alloc-reuse only.
- Attention >15% at pp512: P1-16 promoted to W1; chunk growth
  (P1-15) re-priced (larger chunk ≠ more attn flops total, but
  scores buffer/cache effects measured before default change).
- Quantize+norm >8%: P1-14 promoted; check SIMD quantize
  codegen (dead #3 warning) before fusion.
- B=16 optimal and spills negligible in disasm: close P1-09/10;
  inner loop is dpbusd-throughput-bound ⇒ only AMX (P1-22),
  threading (lane 5), or fewer bytes/token (quant change, out
  of fair-comparison scope, s453 rank 15) move pp materially;
  say so plainly rather than micro-tuning.
- Q6 share of matmat time >40%: P1-19/P1-11-Q6 first within W2.
- pp512/1024 ggml denominator much worse than pp128: chunk
  (P1-15) + attention (P1-16) outrank pp128 micro-levers;
  north-star bench shape decision goes to Jo (which pp length
  counts).
- Any BIT break: stop slice, P1-27 gate, Jo decision before
  KL-based acceptance; proofs never weakened, TU stays UNPROVED
  and labelled as such in every claim.

## 5. Sequencing, dedupe, risks

Order: P1-01 + P1-02 + P1-25 in parallel (profile/micro/protocol)
→ P1-04 → P1-03 → P1-09 → P1-05 → P1-15 → P1-11/12/19 →
P1-06/07 → rest by profile. Each slice: hypothesis in experiment
README before runs, paired labelled benches, BIT gate, archive
on kill with dead-end entry (P1-28). Board dedupe summary:
reuse/extend s561, s562, s567, s569, s581, s587, s591, s597,
s599, s601–s609, s616, s617, s620, s621, s640, s641, s648, s442;
s284 (proved maddubs) and s32 are proof-lane, coordinate only;
s155 blocked, untouched. New rows needed only for P1-03, P1-04,
P1-10, P1-12, P1-20, P1-21, P1-22, P1-26 — and only as board
space frees (92 todo; no refill trigger). Risks: foreign-C
surface growth per ISA tier (oracle-test each, UNPROVED label
never dropped); dual act-layout maintenance during transition;
autotune cache poisoning across machines (key by CPU flags);
chunk growth RSS; exp BIT in P1-06; runner-variance overclaiming
— every ratio carries [machine tN] and paired denominator, or
it does not ship in a report.
