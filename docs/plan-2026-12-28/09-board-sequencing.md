# Lane 9/10 — Board audit, sequencing, estimation (llm.rattle)

Planning only, 2026-12-28 14:40 IST. Pin: origin/main `adbfb77`, board
570 done / 92 todo / 1 doing (s284) / 6 blocked (s38 s42 s155 s175 s196
s209), max s669. No kanban edits in this lane; every verdict below is a
proposal for Jo / row owners. Only own rows may be edited later.

## Headline verdict

**Do not refill. Sequence, prune, then work.** Todo is 92, far above the
queue-rule trigger (refill to ≥100 only when todo ≤10, CLAUDE rule 7).
Jo's "plan all tasks" + "continue with next lever" does not create a
refill obligation; it creates a *sequencing* obligation. The board's
problem is not quantity, it is that Refill2 (s561–s659, generated
2026-12-28 when todo hit ≤10) is largely a mechanical "2 / confirm /
quiet" echo of the s460–s559 wave that is now done, written against a
pre-VNNI baseline, and then overtaken by three landings: shipped
`engine-v20-vnni` (rollback decode2, keep-listed), archive cleanup
S0–S6 complete (268 dirs + 26 docs files, 1,229,838 lines out of the
live tree, 35 live top dirs, zero deletes), and the proved vpdpbusd
dot crate (PRs #308–#311). A quiet-confirm row whose hypothesis was
priced on kvauto/decode2 numbers is not evidence about v20; claiming
it unchanged spends the scarcest resource (quiet VM bench windows) to
re-measure a dead baseline.

Audit result over all 99 open rows (92 todo + 1 doing + 6 blocked):

| Verdict | Count | Meaning |
|---|---:|---|
| KEEP | 20 | distinct north-star/quality/gated value, claim as written (note refresh only) |
| EXTEND | 17 | keep but rebase scope/hypothesis on shipped v20 or absorb merged rows before claiming |
| MERGE | 34 | duplicate of another open row or of done work; fold into named target, close as duplicate |
| KILL-propose | 22 | repeat of done wave with no named delta, dead-end family, shipped-default contradiction, or download fence |
| BLOCKED-RECHECK | 6 | stays blocked pending Jo go-ahead / owner recheck; sub-action named per row |
| **Total** | **99** | surviving todo after prune: **36** (20 KEEP + 16 todo EXTEND) + 1 doing |

Pruning 56 rows (34 merge + 22 kill) is not "losing work": every merged
row's question survives inside its target, and every killed row cites
the done row(s) that already answered it. What pruning buys is claim
order clarity — an agent picking the next row should hit the next
lever, not the alphabetically-next echo. It also delays the refill
trigger honestly: at the burn rate below, todo ≤10 arrives after
W+1, not during W-next, so refill themes can be chosen from W-next
evidence instead of guessed now.

Three structural findings drive the verdicts:

1. **Refill2 echo.** Spot-check of done titles (`.kanban/items.jsonl`,
   last-line-wins) shows s460–s559 already cover, family by family,
   almost every Refill2 theme: prefill s460–s468, decode s469–s478,
   kernel s479–s488, threading s489–s493, fusion s494–s498, KV
   s499–s506, proved s507–s513, correctness s514–s519 + s532–s534,
   bench s520–s527, loader s528–s531 + s535–s545. Refill2 rows that
   merely add "2/confirm/quiet/idle2" to a done title with no new
   mechanism are KILL/MERGE; rows naming a genuinely new form
   (pairj gate+up, q8tail engine integration, prefix session API,
   KL f16-vs-f32) are KEEP/EXTEND. The s560–s584 subset already
   executed (gateup quad, swiglu staging, transpose, epilogue,
   hoists, kvwrite bundle, attn pair, rope hoist, embed cache,
   dispatch clock, argmax, sampler threshold, Q4 roofline, Q5
   probe, repack) proves the wave was partially consumed; the
   parked remainder (s561 s562 s566 s567 s569 s575 s581 s583, wave
   35–39, parked 06:50) carries hypotheses/evidence in `quill/sNNN`
   branches that must be read at claim time, not assumed.
2. **VNNI obsoletion.** Anything whose value was "confirm X on the
   shipped engine" must be re-priced on v20 or dropped: s649
   (decode2 fair) is dead outright; s590/s591 (t2), s561/s562
   (tile/chunk), s648 (fair7) survive only as v20 measurements.
   s32 (Q6 asm maddubs) and s38 (matvec threading decision) are
   superseded by the proved vpdpbusd path and shipped v20.
3. **Fence rows.** s654/s657/s658 (Qwen3.5/3.8 tokenizer/hybrid/
   loader) sit behind the standing fence: Qwen 3.5/3.8/4 downloads
   need Jon's authorisation, and only four Qwen4 quants are
   authorised (s442). Lemonbuds' T-Qwen4-35B-A3B card and CPU-llms
   Bonsai/Qwen3.8 material are inspiration and licence context
   (`docs/CPU-LLMS-IDEAS.md`, Apache-2.0, no code copied), not
   download authorisation. Kill the rows; if Jo authorises, they
   return as scoped rows with sha256 gates, not as standing bait.

## Full audit table (99 open rows)

Wave = where the surviving/target row is sequenced (— = closed by
this proposal). Reasons cite done rows / shipped state / dead-ends;
"v20" = shipped engine-v20-vnni at pin.

| ID | St | Title | Verdict | Wave | One-line reason |
|---|---|---|---|---|---|
| s284 | doin | 4-accumulator proved maddubs kernel (unroll asm fn, keep proof) | EXTEND | W-next | 4-acc ILP = Lemonbuds #3; proved vpdpbusd landed #308-311, rebase proof+bench on shipped v20, s285 done |
| s38 | bloc | Matvec Q4_K full matrix, threading decision | BLOCKED-RECHECK | W+2 | merge→s590/s591: Rattle matvec now built/shipped v20, Ryzen timing premise stale; owner claude, recheck 2026-12-29 |
| s42 | bloc | RMSNorm proof/contract | BLOCKED-RECHECK | W+2 | merge→s175: exact duplicate RMSNorm contract; proof-rmsnorm/ live post-archive; owner claude |
| s155 | bloc | Embedding lookup Q6_K row dequant bench | BLOCKED-RECHECK | W+1 | embed Q6 dequant: s477/s576 embed-cache done, narrow to uncached-row cost only; needs Jo go-ahead |
| s175 | bloc | Proof: RMSNorm contract | BLOCKED-RECHECK | W+1 | canonical RMSNorm proof (absorbs s42); proof-rmsnorm/ kept live; Jo go-ahead + contract freeze first |
| s196 | bloc | CI notebook validation check | BLOCKED-RECHECK | W-next | notebook CI: s556/s557 done, CLAUDE rule 11 owed for v20; cheapest blocked to clear, Jo go-ahead |
| s209 | bloc | Phone bench pack Termux | BLOCKED-RECHECK | W+2 | merge→s179: same Termux phone pack; s553-555 prep done; one phone session, not two |
| s32 | todo | Q6_K asm maddubs kernel | MERGE | W-next | →s284/s444: Q6 maddubs superseded by proved vpdpbusd dot + v20-vnni shipped; no separate asm kernel |
| s69 | todo | Qwen3-1.7B Q4_K_M download + verify | MERGE | W+1 | →s167: verbatim duplicate 1.7B download; HF 403 note transfers, single sha256 gate |
| s167 | todo | Qwen3-1.7B Q4_K_M download+validate+QA+bench | KEEP | W+1 | 1.7B scale check distinct from 0.6B north star; gated: download auth + RAM/disk budget first |
| s168 | todo | Qwen3-4B Q4_K_M validate+bench (RAM budget) | KEEP | W+2 | 4B RAM-budget validate; only after s167 pipeline proven, else two downloads debug same loader |
| s179 | todo | Phone Termux build of engine + bench realme 7050 | KEEP | W+2 | absorbs s209; realme Termux is only ARM datapoint, prep s553-555 done; Jo phone window required |
| s420 | todo | Long-ctx KV-f16 idle speed bench ctx4096 | KEEP | W+1 | long-ctx KV-f16 ctx4096 still owed; absorbs s614 RSS model; idle-window bench, memory gate |
| s442 | todo | Qwen4 35B-A3B Q4_K_M download and validate | KEEP | W+1 | Qwen4 35B-A3B authorised quant; absorbs s659; sha256+arch header only, no loader duplication s114 |
| s444 | todo | Wire proved Q4_K Q6_K dots into engine hot path | EXTEND | W-next | core next lever: proved Q4/Q6 dots into v20 hot path, mixed-verdict gate; absorbs s32 |
| s445 | todo | q8k-quantize proved crate CI green | MERGE | W+1 | →s622: s509 lemmas done, proof-q8quant/ live; one CI-green row, not two |
| s561 | todo | Q6 tile R8 confirm quiet | EXTEND | W-next | Q6 tile R8 parked wave35: rebase hypothesis on v20-vnni (pre-VNNI numbers void), quiet paired |
| s562 | todo | chunk64 vs128 pp512 | EXTEND | W-next | chunk64/128: s463 sweep pre-v20; retest only pp512 chunk on v20, else kill at claim |
| s566 | todo | rowgroup g64 quiet | MERGE | W+1 | →s597: rowgroup g64 = prefill tile partition family s468; one partition experiment |
| s567 | todo | attn kvouter quiet pp512 | EXTEND | W+1 | attn kvouter pp512 parked; distinct from s464 slab, rebase v20 + ctx512 only |
| s569 | todo | transpose rb512 quiet | MERGE | W-next | →P9-02: transpose rb512 is data-movement diet sub-case s406/s462/s565; no standalone quiet run |
| s575 | todo | norm fuse quiet | KILL | — | norm fuse: s476 probe + s497 residual-norm done, s605 guard covers remainder; no v20 delta named |
| s581 | todo | Q6 roofline stage2 | KEEP | W-next | Q6 roofline stage2 after s480/s580 Q4; decides if Q6 logits/embed is next kernel lever |
| s583 | todo | Q8 matvec integrate probe | EXTEND | W-next | Q8 matvec integrate: s482 candidate + s582 Q5 probe done; v20 dispatch slot decision, exact gate |
| s585 | todo | prefetch d16 candidate | KILL | — | prefetch d16: s130 sweep + s485 touch sweep done, DEAD#5 paced-prefetch family; unchanged retry barred |
| s586 | todo | cacheblock rgp confirm | MERGE | W+1 | →s597: cacheblock rgp = s486 cache-blocking probe confirm; fold into partition wave |
| s587 | todo | simd quant fused candidate | KEEP | W+1 | SIMD quant fused: s487 variants done but fusion into norm-quant s145/s605 path untested on v20 |
| s588 | todo | i16 q128 fence assert | MERGE | W+1 | →s628: i16 q128 fence is s488 audit + i16 bounds crate; assert lives in crate CI |
| s589 | todo | origdrop load parallel | MERGE | W+1 | →s653: origdrop load parallel = s452/s484 + parallel-load; one load experiment |
| s590 | todo | t2 decode quiet confirm | EXTEND | W-next | t2 decode: s489 done pre-v20; v20 t2 scaling is staffing-critical, absorbs s38 threading decision |
| s591 | todo | t2 prefill quiet confirm | EXTEND | W-next | t2 prefill: s490 done pre-v20; pair with s590 same quiet window, absorbs s644 fair arm |
| s592 | todo | false sharing argmax fix | KEEP | W-next | false-sharing argmax fix: s491 audit done, fix itself open; cheap, decode tail latency |
| s593 | todo | minbytes class autotune | MERGE | W+1 | →s590: minbytes autotune s492 sweep done; retune only as t2 dispatch parameter, not own bench |
| s594 | todo | load t3 confirm | MERGE | W+1 | →s653: load t3 = s493 load-parallel scale; single parallel-load row |
| s595 | todo | pool wake latency | KEEP | W+1 | pool wake latency: distinct from s491/s492, gates stages-without-barriers P9-05 |
| s596 | todo | range split logits t2 | KEEP | W+1 | range-split logits t2: Q6 logits slice s469 + t2; only if s590 shows t2 decode wins |
| s597 | todo | prefill tile partition | EXTEND | W+1 | prefill tile partition absorbs s566+s586; Lemonbuds #1/#9 form, v20 tiles only |
| s598 | todo | decode attn partition | KEEP | W+2 | decode attn partition: ctx-dependent, after s420 long-ctx numbers; short-ctx attn too small |
| s599 | todo | quant partition | MERGE | W+1 | →s587: quant partition is fused-quant threading sub-case; one quant experiment |
| s600 | todo | qk ss parallel candidate | KEEP | W+1 | qk ss parallel: s494 qk-norm/rope/kv v2 done, parallel form distinct; t2-dependent |
| s601 | todo | gateup pairj quiet | EXTEND | W-next | gateup pairj: s465/s495/s563 quad done; pair form = Lemonbuds #1 gate+up co-location, v20 only |
| s602 | todo | swiglu dfact quiet | MERGE | W+1 | →s587: swiglu dfact s466/s496/s564 done thrice; remainder is quant-fusion input path |
| s603 | todo | resid fsimd quiet | KILL | — | resid fsimd: s497 residual-norm candidate done, no new mechanism vs v20 named in note |
| s604 | todo | online softmax close | MERGE | W+1 | →s607: online softmax s148/s498 done; close-out = denom crate s629 + guard s623, one row |
| s605 | todo | norm quant guard | KEEP | W+1 | norm-quant guard: correctness fence for s587 fusion; cheap exact assert, claim with s587 |
| s606 | todo | rope kv f16 fuse | KEEP | W+2 | rope+kv-f16 fuse: s146 fused rope/kv-append pre-kvauto; only after s420 f16 speed known |
| s607 | todo | attn softmax denom | EXTEND | W+1 | attn softmax denom absorbs s604; proof-softmax/ live, s176/s318 done; engine denom exactness |
| s608 | todo | embed norm fuse | KILL | — | embed norm fuse: s477/s576 embed cache done, embed is 1 row/token, no roofline case (s581 decides) |
| s609 | todo | logits sampler fuse | MERGE | W+2 | →P9-04: logits-sampler fuse only matters with glance prune; s471/s472/s579 done standalone |
| s610 | todo | f16 K-head hybrid candidate | KEEP | W+2 | f16 K-head hybrid: s499 tail hybrid done, per-head form distinct; needs s420+s639 quality gate |
| s611 | todo | q8tail engine confirm | EXTEND | W+1 | q8tail engine confirm: s500 candidate + Lemonbuds #7 per-dim q8+f16 tail; engine integration, KL gate |
| s612 | todo | prefix session integrate | EXTEND | W+1 | prefix session integrate: s418/s424/s501 + Lemonbuds #6/#11; session API, not another model probe |
| s613 | todo | slab qreg close | MERGE | W+1 | →s567: slab qreg s464/s502 done twice; kvouter row carries remaining slab question |
| s614 | todo | longctx RSS model | MERGE | W+1 | →s420: longctx RSS model s503 profile done; RSS measured inside ctx4096 bench, not modelled alone |
| s615 | todo | auto threshold cap2048 | KILL | — | auto threshold cap2048: s504 reprice done, kvauto T=4096 shipped v19/v20; cap2048 contradicts shipped default |
| s616 | todo | kvwrite f32 bundle | MERGE | W+1 | →s611: kvwrite f32 bundle s505/s572 done; write path decided by q8tail integration |
| s617 | todo | kvread cvtph candidate | KEEP | W+2 | kvread cvtph: s506 read-bandwidth profile done, convert-instruction form untested; long-ctx only |
| s618 | todo | kv f16 convert guard | MERGE | W+2 | →s610: kv f16 convert guard is hybrid correctness fence; claim together or not at all |
| s619 | todo | kv block layout | KEEP | W+2 | kv block layout: layout change is irreversible-ish, needs s610/s611/s617 verdicts first; design-only row |
| s620 | todo | q4k CI exact asserts | MERGE | W+1 | →s444: q4k CI asserts s507 audit done; asserts land with proved-dot wiring, not separately |
| s621 | todo | q6k CI exact asserts | MERGE | W+1 | →s444: q6k CI asserts s508 audit done; same wiring PR family as s620 |
| s622 | todo | q8k transplant proved build | EXTEND | W+1 | q8k transplant absorbs s445; proof-q8quant/ + s509 lemmas; CI-green gate, no contract weakening |
| s623 | todo | attn guard tier0 | MERGE | W+1 | →s607: attn guard tier0 s510 scope done; guard asserts ride denom row |
| s624 | todo | tokenizer merge spec | KILL | — | tokenizer merge spec: s511 BPE scope + proved-tokenizer-bpe-s511/ live; spec without consumer |
| s625 | todo | loader header spec | KILL | — | loader header spec: s512 GGUF scope + proved-loader-gguf-s512/ live; s442 header check is consumer |
| s626 | todo | sampler topk spec | KILL | — | sampler topk spec: s513 scope + s472/s579 integrate done; no open sampler defect named |
| s627 | todo | quantize producer assert | MERGE | W+1 | →s622: quantize producer assert = q8k transplant producer side; one crate, one CI gate |
| s628 | todo | i16 bounds crate | EXTEND | W+1 | i16 bounds crate absorbs s588; s488 audit done; fence for VNNI i16 accumulation overflow |
| s629 | todo | softmax denom crate | MERGE | W+1 | →s607: softmax denom crate s510/s318 scope done; crate only if denom row needs it |
| s630 | todo | KL top suppression root | KEEP | W-next | KL top suppression root: s430/s514 harness done, root cause open; quality gate for all kernel wins |
| s631 | todo | ppl genre expand2 | KILL | — | ppl genre expand2: s515 expand + bench-perplexity/ keep-live; genre split no decision attached |
| s632 | todo | greedy diff prompts2 | MERGE | W+1 | →s630: greedy diff prompts2 s516 expand done; new prompts ride KL root-cause harness |
| s633 | todo | tokenizer golden2 | KILL | — | tokenizer golden2: s275/s435/s517 three golden waves done; no new tokenizer surface until s442 |
| s634 | todo | sampler seeded2 | KILL | — | sampler seeded2: s518 expand done, s535/s536 quality/probe done; no defect named |
| s635 | todo | arch synthetic2 | MERGE | W+1 | →s442: arch synthetic2 s519 done; synthetic arch only useful as Qwen4 loader fixture |
| s636 | todo | chat template2 | KILL | — | chat template2: s534 audit done; template change needs model-specific prompt defect, none named |
| s637 | todo | added token2 | KILL | — | added token2: s532 audit done; revisit only on s167/s442 tokenizer diff |
| s638 | todo | byte fallback2 | KILL | — | byte fallback2: s533 audit done; same trigger as s637, not a standing row |
| s639 | todo | KL f16 vs f32 | KEEP | W+1 | KL f16 vs f32: quality gate s610/s606/s420 all depend on; s188 ppl gate pre-kvauto, KL form new |
| s640 | todo | pp256 quiet fair | MERGE | W-next | →s648: pp256 s520 done; one fair suite on v20, not ten quiet rows competing for VM |
| s641 | todo | pp1024 quiet fair | MERGE | W-next | →s648: pp1024 s521 done; suite arm only |
| s642 | todo | decode ctx512 quiet | MERGE | W-next | →s648: decode ctx512 s522 done; suite arm only |
| s643 | todo | decode ctx2048 quiet | MERGE | W+1 | →s420: decode ctx2048 s523 done; long-ctx bench carries ctx2048+4096 arms |
| s644 | todo | t2 fair quiet | MERGE | W-next | →s591: t2 fair s524 done pre-v20; t2 prefill row owns ggml t2 arm |
| s645 | todo | loadmode idle2 | KILL | — | loadmode idle2: s525 idle done, s452 orig-drop/mmap priced; load is not north-star gap |
| s646 | todo | sampler idle2 | KILL | — | sampler idle2: s526 idle + s193 quiet done; sampler not in s410 matmat 86% decode model |
| s647 | todo | longgen drift2 | MERGE | W-next | →s648: longgen drift2 s527 done; drift check is suite soak arm, Lemonbuds #18 discipline |
| s648 | todo | pp128 fair7 | EXTEND | W-next | pp128 fair7 = THE v20 baseline suite, absorbs s640-642/s647; paired vs ggml [VM t1], quiet window |
| s649 | todo | decode2 fair ggml2 | KILL | — | decode2 fair ggml2: decode2 superseded, v20-vnni shipped + s660 promotion history; baseline is s648 |
| s650 | todo | GGUF fuzz2 | MERGE | W+1 | →s442: GGUF fuzz2 s528 expand + fuzz-gguf/ live; fuzz corpus grows from Qwen4 header, not alone |
| s651 | todo | metadata audit3 | KILL | — | metadata audit3: s529 audit v2 done; third audit no new arch until s442 lands |
| s652 | todo | mmap zero-copy | KEEP | W+2 | mmap zero-copy: s66/s452/s530 priced design, implementation open; RSS/startup, Lemonbuds shelf-adjacent |
| s653 | todo | parallel load2 | EXTEND | W+1 | parallel load2 absorbs s589/s594; s493/s531 done pre-archive; load-time only, batch with s652 design |
| s654 | todo | tokenizer qwen35 encode | KILL | — | tokenizer qwen35 encode: Qwen3.5 fence — downloads need Jon auth, none recorded; synthetic-only value nil |
| s655 | todo | sampler topp2 | KILL | — | sampler topp2: s536 top-p probe exact done; repeat with no defect/decision |
| s656 | todo | MoE cache2 | MERGE | W+1 | →P9-09: MoE cache2 s538 sim done; expert-shelf form (Lemonbuds #10) supersedes cache2 framing |
| s657 | todo | Qwen35 hybrid2 | KILL | — | Qwen35 hybrid2: s542 candidate done + Qwen3.5 download fence; no auth, no row |
| s658 | todo | Qwen38 loader2 | KILL | — | Qwen38 loader2: s543 candidate done + Qwen3.8 download fence; Lemonbuds Bonsai licence ≠ download auth |
| s659 | todo | Qwen4 loader2 | MERGE | W+1 | →s442: Qwen4 loader2 s544/s545 done; loader work follows authorised 35B validate, not precedes |

Reading note: MERGE targets are always a surviving row (KEEP/EXTEND/
BLOCKED) or a P9 proposal in §5, never another MERGE/KILL row, so
closing merges cannot orphan a question. KILL rows name their done
evidence so Jo can veto any single kill without re-auditing the wave.

## 1. Duplicate map (condensed)

Within Refill2: bench s640–s647/s649 → s648 suite (9 rows, 1 quiet
window instead of 10); threading s593→s590, s594→s653, s599→s587;
fusion s602→s587, s604→s607; KV s613→s567, s614→s420, s616→s611,
s618→s610; proved s620/s621→s444, s623/s629→s607, s627→s622,
s588→s628; correctness s632→s630, s635→s442; loader s650→s442,
s656→P9-09, s659→s442; kernel s586→s597, s589→s653; prefill
s566→s597, s569→P9-02. Older duplicates: s69→s167 (verbatim),
s42→s175 (verbatim), s209→s179, s32→s284/s444, s445→s622.
Versus done: every KILL row in the table cites its done predecessor;
the densest families are correctness-expand (s631/s633/s634/s636/
s637/s638 vs s515/s517/s518/s534/s532/s533), sampler (s646/s655 vs
s526/s536), loader-audit (s651 vs s529) and proved-scope (s624/
s625/s626 vs s511/s512/s513, whose crates `proved-tokenizer-bpe-
s511/`, `proved-loader-gguf-s512/` are live keep-list dirs — the
scope question is answered and embodied, a spec row adds nothing).

## 2. Waves

### W-next — the next lever (claim first, ~12 surviving rows + 3 P9 swaps)

North-star logic: shipped v19-kvauto vs ggml paired [VM t1] was
pp128 0.538 / decode 0.773 (bench-fair6), pp512 0.523 / tg 0.670;
matmat modelled 79.9% prefill / 85.9% decode (s410). v20-vnni moved
the kernel; nobody has a fair v20 baseline, a proved-dot hot path,
or a prefill data-movement diet. That trio is the next lever, in
Lemonbuds order: #1 prefill data-movement diet, #3 multi-accumulator
ILP, #18 bench/quality audit discipline (whole-model, KL/top-k,
interleaved A/B). W-next composition, in claim order:

1. **s648 EXTEND** pp128 fair7 → v20 fair suite (absorbs s640 s641
   s642 s647): pp128/256/512/1024 + decode ctx512 + longgen soak,
   paired interleaved vs ggml [VM t1], exact checksum gate. This is
   the denominator every later claim divides by; nothing else
   benches quiet until it lands.
2. **s284 EXTEND** (doing, jewel) 4-accumulator proved maddubs:
   finish proof rework + bench on v20; Lemonbuds #3 form. Unblocks
   s444 dispatch choice.
3. **s444 EXTEND** wire proved Q4_K/Q6_K dots into v20 hot path
   (absorbs s32 s620 s621): mixed-verdict or --unproved+asm gate,
   checksum match, no weakened contracts. Integration-class risk.
4. **P9-02** prefill data-movement diet probe (absorbs s569):
   position-major results, weights in L1, cache-bypassing inputs,
   gate+up co-location — Lemonbuds #1, reimplemented in Rattle
   with citation, no copied code.
5. **s601 EXTEND** gateup pairj (the co-location half of #1 that
   already has a row; claim with P9-02, same agent, shared bench).
6. **s561 EXTEND** Q6 tile R8 quiet on v20 (parked branch evidence
   read first) + **s581 KEEP** Q6 roofline stage2: together decide
   whether Q6 (logits/embed) or Q4 is the binding kernel.
7. **s562 EXTEND** chunk64 vs128 pp512 on v20; **s583 EXTEND** Q8
   matvec integrate probe (dispatch-slot decision vs Q4/Q5/Q6).
8. **s590+s591 EXTEND** t2 decode/prefill on v20 (absorbs s38
   s593 s644): staffing-critical — if t2 scales on v20, every
   later wave's parallelism cap changes. **s592 KEEP** false-sharing
   argmax fix rides the same agent (decode tail, no quiet bench).
9. **s630 KEEP** KL top-suppression root cause (absorbs s632):
   quality gate; a kernel win that moves KL is not a win
   (Lemonbuds #18). No bench contention, runs parallel.
10. **s196 BLOCKED-RECHECK** CI notebook validation for v20
    (CLAUDE rule 11: Colab notebook current in same PR as engine
    change) — clear first if Jo says go; cheapest blocked row.

Explicitly not W-next: downloads (s167/s442), phone (s179), long-ctx
(s420) — all gated/idle-window work that would consume the quiet VM
or Jo's attention before the baseline exists.

### W+1 — integrate and widen (~19 surviving rows)

KV/session: s611 q8tail engine, s612 prefix session, s567 kvouter,
s420 long-ctx ctx4096 (+s643/s614 arms), s639 KL f16-vs-f32 (gate
for s420/s610), s597 tile partition (+s566/s586). Fusion/quant:
s587+s605 (claim as pair), s600 qk-ss parallel, s607 softmax denom
(+s604/s623/s629). Proved: s622 q8k (+s445/s627), s628 i16 bounds
(+s588), s175 RMSNorm proof if unblocked, s155 embed bench narrowed.
Models/loader: s167 1.7B, s442 Qwen4 validate (+s635/s650/s659),
s653 parallel load (+s589/s594). P9-03 tuple-lookup, P9-05 stages,
P9-09 expert shelf sim join here if Jo approves swaps (§5).

### W+2 — gated, long-ctx, and layout decisions (~13 surviving rows)

s168 4B, s179+s209 phone Termux (Jo window), s598 attn partition,
s606 rope-kv-f16, s610 f16 K-head (+s618), s617 kvread cvtph,
s619 kv block layout (design-only until s610/s611/s617 verdicts),
s652 mmap zero-copy, P9-04 glance prune (+s609), P9-10 sampled
long-ctx attention sim. Blocked s38/s42 close as merges into
s590/s175 in this window if owners concur. Nothing in W+2 may
claim before its named gate (s420 numbers, s639 KL, Jo phone/
download windows) — that is the point of the wave boundary.

## 3. Staffing, parallelism caps, bench-quiet windows

Agents: Jewel, Quill, Claude Code, commandcode. Claim-before-work,
own rows only, batch 3–5 tasks/agent, lean briefs, ~2M raw-token
cap/agent, no poll loops (cheap hooks / completion handoffs only).

- **Quiet-bench cap = 1.** The VM is the bench machine; two paired
  benches at once invalidate both. Exactly one agent holds the
  quiet window at a time, labelled [VM t1] (or t2 for s590/s591
  arms), interleaved A/B in the same minutes (Lemonbuds #18).
  All other agents do proof/correctness/design/CI work that does
  not load the VM. Bench queue order = claim order §2; s648 first,
  then s284 bench, s561/s581, s562, s590/s591, P9-02/s601.
- **Suggested lanes.** Jewel: s284 (already doing/owner) → s444 →
  s622/s628 proved lane. Quill: s648 suite → s561/s562/s581 parked-
  branch continuity (wave35–39 evidence is Quill's) → s597.
  Claude Code: s630 KL → s607/s175 proof-adjacent → s38/s42 merge
  concurrence (owner). commandcode: s590/s591/s592 threading →
  P9-02/s601 data-movement → s583 dispatch. Lanes are defaults,
  not ownership; claim rule governs.
- **Integration cap = 1 engine-touching PR in flight** (s444, then
  s611, then s612): engine-v20-vnni is shipped/keep-listed, archive
  rule 13 + keep-list (`tools/archive_keep.json`) mean engine PRs
  must not resurrect archived dirs without `git mv` + reason.
  Kernel probes live in new experiment dirs; promotion is Jo's call.
- **Hypotheses rule 12** on every claim: pre-register hypothesis,
  exactness gate, paired-bench plan before code; parked rows
  (s561 etc.) must first read `quill/sNNN` branch evidence and
  either adopt or explicitly supersede its hypothesis on v20.

Critical path: s648 baseline → s284 proof/bench → s444 wiring →
P9-02/s601 diet → fair re-bench (s648 suite rerun) → Jo promotion
decision. Everything else is off-path and must not block it; in
particular downloads/phone/long-ctx never gate the kernel lever.
Slack: s630 KL and s196 notebook are parallel-safe; s590/s591 t2
verdict can re-staff W+1 but does not gate W-next kernel claims.

## 4. Estimation (pre-registered, Bayesian-adjusted)

Model: per-class lognormal multiplier posterior, n=65, median
×0.25–0.31 vs naive serial estimates (parallel waves run faster
than serial guesses); integration/release class is the known
overrun tail (multiplier up to ~×1.0–1.5). Estimates below are
wall-clock from 2026-12-28 14:40 IST assuming 4 agents, quiet cap
1, batch 3–5/agent, and Jo decisions at wave boundaries only.
Token budget: planning share was ~10k output tokens/lane; execution
budget per wave is raw-token cap ~2M/agent/wave, lean briefs.

| Wave | Rows | Median | p10 | p90 | Clock (median → p90) | Raw tokens |
|---|---:|---:|---:|---:|---|---:|
| Prune + note refresh (§6) | 56 closes | 35m | 20m | 70m | 15:15 → 15:50 | ~0.3M total |
| W-next | 12 + ≤3 P9 | 3.5h | 2h | 7h | 18:10 → 21:40 | ~6M (4 agents) |
| W+1 | ~19 + ≤4 P9 | 6h | 3.5h | 12h | next day ~12:40* → 18:40* | ~8M |
| W+2 | ~13 + ≤3 P9 | 5h | 3h | 11h | +1 day, gated | ~6M |

\* W+1/W+2 clocks assume a working day starting 08:00 IST and Jo
gates (downloads, phone) not on critical path; gated rows slip
without slipping the wave median. Per-class medians inside waves:
quiet-bench confirm 25m (p90 60m, contention-dominated), kernel
probe 45m (p90 2h), proof crate 60m (p90 3h), correctness/loader
30m (p90 75m), integration (s444/s611/s612) 2h (p90 5h, overrun
class), download+validate 40m + transfer (p90 gated). Log actuals
per row at close; update multiplier posterior per class; a wave
that beats p10 twice running means estimates, not agents, change.

## 5. Proposed new tasks (P9-xx) — swaps, not refill

Queue rule forbids refill at todo 92 (36 after prune). New rows are
justified only where Lemonbuds/next-lever analysis found a real gap
no open row covers, and only as **kill-funded swaps** (each P9 row
added retires ≥2 merge/kill rows, net todo still falls) with Jo's
approval. Held as proposals until then; IDs P9-xx are planning IDs,
real s-numbers assigned at insertion (next free ≥s670).

- **P9-01 v20 fair-baseline record + promotion packet.** Hyp: v20
  vs ggml paired pp128/512+decode improves on kvauto 0.538/0.773.
  Gate: s648 suite exact + KL s630 unchanged; packet states
  ship/rollback (decode2) recommendation. Est 45m. Maps: s648,
  s660, Lemonbuds #18. (If s648 note is extended to include the
  packet, P9-01 folds into it — preferred.)
- **P9-02 Prefill data-movement diet probe.** Hyp: position-major
  results + L1-resident weights + cache-bypassing loads cut pp512
  time ≥10% paired [VM t1] exact. Gate: checksum identical, no
  copied CPU-llms code, citation line in experiment dir (Apache-2.0
  §4 if any file derives). Est 2h probe. Maps: s569, s601,
  Lemonbuds #1. W-next.
- **P9-03 Unpack-free / tuple-lookup Q4_K kernel.** Hyp: two
  weights/byte entering product as-is (lookup-width sized) beats
  unpack-then-dot on v20 dispatch. Gate: exact vs proved dot,
  i16 bounds s628. Est 2h. Maps: Lemonbuds #2, s444. W+1.
- **P9-04 Glance head prune.** Hyp: 1-bit/weight bound shortlists
  logits rows, exact survivors only, decode win at KL parity.
  Gate: s630 KL + top-k agreement, fallback exact path. Est 2h.
  Maps: s609, Lemonbuds #12 (not #13, upstream no-gain). W+2.
- **P9-05 Stages-without-barriers threading.** Hyp: ~1000 stages,
  idle thread recomputes late lot, first finisher wins, beats
  barrier pool at t2+. Gate: s595 wake latency + s590 t2 scaling
  first; exact deterministic reduction order. Est 3h. Maps:
  Lemonbuds #9. W+1.
- **P9-06 NOTICE/attribution scaffold.** Hyp: none (compliance):
  repo has no LICENSE/NOTICE; any CPU-llms-derived file needs
  Apache-2.0 text + retained notices + change marks. Gate: Jo
  licence choice for llm.rattle itself. Est 30m. Maps:
  `docs/CPU-LLMS-IDEAS.md` H5. Only if P9-02 ports anything.
- **P9-07 Board hygiene execution row.** Hyp: none: execute §6
  prune/merge/note-refresh as one reviewed PR. Gate: Jo approves
  verdict table; owners concur on s38/s42. Est 35m. Maps: §6.
  (Process row; close on merge, do not let it become standing.)
- **P9-08 Colab notebook v20 refresh.** Hyp: none: rule 11 owed
  since v20 shipped; notebook bench arms = s648 suite. Gate:
  s196 CI validation green; notebook not yet executed in Colab —
  say so. Est 45m. Maps: s196, s556. W-next if s196 unblocks.
- **P9-09 MoE expert shelf simulation.** Hyp: evict by
  P(needed)/layers-until-reuse beats LRU (s538) at 35B-A3B expert
  sizes on disk. Gate: sim only, no download beyond s442; lossless
  packed form priced. Est 90m. Maps: s656, Lemonbuds #10. W+1.
- **P9-10 Sampled long-context attention sim.** Hyp: 4-bit key-half
  estimate + inverse-odds sampling + exact heavy hitters holds KL
  at ctx≥8192. Gate: sim + s639 KL method; no engine change.
  Est 90m. Maps: Lemonbuds #8, s420. W+2.

Not proposed, deliberately: draft/MTP speculation (Lemonbuds #4,
gated, no draft head), echo drafting (#5, DEAD s426), compact
ternary weights (#15, breaks fair Q4_K_M comparison), many-request
serving (#17, out of north-star scope), AMX/foreign-C (trust gate),
per-row Q8 KV / prompt-lookup / software-prefetch unchanged forms
(DEAD-ENDS). Naming these as non-rows prevents refill from
resurrecting them next cycle.

## 6. Kanban hygiene proposals

1. **Execute prune as one PR** (P9-07): 34 merges closed as
   duplicate-of-target with pointer note, 22 kills closed with
   done-evidence citation. Owners edit only own rows; unassigned
   Refill2 rows edited by the executing agent under Jo's approval
   of this table. s38/s42 (claude) and s284 (jewel, doing) need
   owner concurrence, not silent edits.
2. **Note quality bar** for surviving 36: every note gets (a)
   hypothesis + exactness gate, (b) baseline = v20 `adbfb77` or
   later pin, (c) bench label [machine + threads], (d) evidence
   link (branch/PR/dir) or "no evidence yet". Current Refill2
   boilerplate ("hypotheses before/checked…") is not a hypothesis;
   replace at claim, reject claims that copy it unchanged.
3. **Stale doing s284**: doing since before #308–#311 landed; note
   already records proved crate landed, remaining = 4-acc unroll.
   Refresh note with v20 pin + bench plan at W-next claim; if no
   movement in W-next window, return to todo with reason rather
   than leaving a zombie doing (board shows 1 doing — it should
   mean someone is actually on it).
4. **Blocked recheck dates**: s196 recheck immediately (Jo
   go-ahead, W-next); s175/s155 recheck at W+1 start; s38/s42
   merge concurrence by W+2; s209 folds into s179 at prune.
   Blocked rows without a recheck date or named unblocker are
   how s38/s42 survived two engine generations.
5. **Evidence links post-archive**: notes citing pre-archive paths
   resolve by prepending `archive/` (archive/README rule); do not
   rewrite history rows, but surviving rows' notes must cite live
   paths (`engine-v20-vnni/`, `proof-q8quant/`, `bench-fair6/`).
6. **Title hygiene**: surviving rows keep IDs; retitle only where
   scope changed (s648 → "v20 fair suite pp128-1024+decode",
   s611 → "q8tail engine integrate + KL gate"). No renumbering.

## 7. Refill trigger forecast

After prune: 36 todo. Burn: W-next closes ~12, W+1 ~19 → todo hits
≤10 during late W+1 (median: day 2 afternoon IST; p90: day 3).
Only then does rule 7 fire: refill to ≥100 in one reviewed batch,
themes chosen from W-next/W+1 evidence — expected: (a) whichever
kernel family won (Q6 vs Q4 vs tuple-lookup) ×10, (b) threading/
stages if t2 scaled ×10, (c) KV long-ctx forms that passed KL ×10,
(d) proved-crate coverage of the new hot path ×10, (e) Qwen4/MoE
if s442 validated ×10, (f) correctness/KL expansion tied to a
named defect ×10, (g) bench suite arms for the new baseline ×10,
(h) loader/mmap/shelf ×10, (i) fusion remainders with mechanism
×10, (j) docs/tools/hygiene ×10. Refill rows must each name the
done row they extend and the delta — the Refill2 echo failure mode
("2/confirm/quiet" with boilerplate note) is the anti-pattern to
lint against, ideally with the s552 hypotheses-checker script.
If Jo declines the prune, todo stays 92 and refill is still not
triggered; sequencing §2 applies unchanged, agents just claim
around the echo rows — slower, same critical path.

## 8. Decisions for Jo (defaults in brackets)

1. Approve prune table (34 merge / 22 kill / 20 keep / 17 extend)?
   [yes, veto per-row by ID]
2. New P9 rows as kill-funded swaps, P9-02/P9-08 in W-next?
   [yes P9-02 + P9-07; hold rest to W+1]
3. Unblock s196 notebook CI (+P9-08 v20 refresh) now? [yes]
4. Unblock s175 RMSNorm proof / s155 embed bench at W+1? [s175 yes, s155 narrowed only]
5. s38/s42 merge concurrence request to claude? [yes]
6. Download windows: s167 1.7B then s442 Qwen4 in W+1? [yes, sequential, sha256-gated]
7. Phone Termux session (s179) in W+2 — Jo window? [yes, Jo picks time]
8. Quiet-bench cap 1 + claim order §2 as standing wave rule? [yes]
9. Promotion gate: v20 successor ships only on s648-suite rerun +
   KL parity + Jo call? [yes]
10. Licence/NOTICE scaffold P9-06 before any CPU-llms-derived code? [yes, and reimplement-don't-copy default]

## 9. Risks / open questions

- Parked-branch evidence (`quill/s561` etc.) may already answer
  s561/s562/s567 on a pre-v20 baseline; claimants must read before
  re-benching or W-next pays twice. If branches are lost, say so
  in the row — do not reconstruct from memory.
- Quiet VM availability is assumed, not verified, at 14:40 IST;
  if the VM is contended, s648 slips and W-next median moves to
  p90 — proof/KL lanes proceed regardless.
- v20 fair numbers may already beat ggml on some arm; promotion
  packet (P9-01) must not pre-commit to "next lever = more kernel"
  if the gap has moved to threading or KV.
- Estimation multiplier ×0.25–0.31 is n=65 across classes;
  integration rows (s444/s611/s612) carry the overrun tail and
  are sequenced one-at-a-time for exactly that reason.

## Appendix — claim-order checklist (copy into wave brief)

W-next claim order (one quiet bench at a time, in this order):
s648 → s284 bench → s444 → P9-02+s601 → s561 → s581 → s562 → s583 →
s590+s591 (+s592 same agent) → s630 (parallel, no bench) → s196/P9-08
(if unblocked). Each claim: read parked-branch evidence if any,
pre-register hypothesis + exact gate + [VM tN] bench plan in the row
note, batch 3–5 rows/agent, log estimate (median/p10/p90) before
starting and actual at close. Close-out per row: exact checksum
result, paired median vs ggml or vs v20 baseline, KL/top-k where
numerics moved, evidence path (live tree or `archive/`-prefixed),
and verdict — landed / candidate-parked / dead-end with
`docs/DEAD-ENDS.md` entry. Promotion of any candidate engine
remains Jo's call on the s648-suite rerun; no agent promotes,
downloads Qwen3.5/3.8/4 beyond s442's authorised quant, or weakens
a proof contract inside this plan. If a claim discovers its row is
already answered by done work, close it as merge/kill citing that
row and claim the next in order — that is the prune working as
intended, not scope loss. Wave ends when critical path (§3) lands
or hits p90; report board delta (done/todo/doing/blocked counts)
at wave end, not a status-file tail.
