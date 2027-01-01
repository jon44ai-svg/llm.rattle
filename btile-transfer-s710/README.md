# s710 B-tile transfer 1.7B/4B + s686 auto-RAM portable-store drop

Base origin/main d808224, branch jewel/night-s710-btile.
Landed inputs only: engine-v20-btile candidate (s696/s697,
PR #386, B8 Q4/B4 Q6 tile cap, Quill s696 row untouched)
+ s686 auto-RAM (PR #469, merged): streamed TU chunk build,
auto bench reps before remaining TU, RAM guard vs
MemAvailable. s686 landed in engine-v20-vnni only; this
lane ports its exact patch (9c632c4: engine.rt 391,
vnni_decode.c 87, vnni_decode.h 11 lines — same stat)
into engine-v20-btile, so the B-tile candidate inherits
the portable-store drop for 1.7B/4B auto mode. Shipped
engine-v20-residue/vnni, KV, qwen4, proved crates
untouched. No promotion, no downloads.

On-disk check 2027-01-01: ~/workspace/models has ONLY
Qwen3-0.6B-Q4_K_M.gguf (sha256 ac2d9771...d524a exact).
1.7B (pin b139949c... s167) and 4B (pin f6f85177...
s168) GGUFs NOT on disk; ggml binary not checked/used.
So 1.7B/4B Paris+paired legs cannot run tonight; gate
stays open on those, mechanism gated at 0.6B + guard
override (same shape logic is metadata-driven, s167/s168).

## Hypotheses (before build/bench)

Host: [VM EPYC-9D25 t1], MemAvailable ~0.75GB at claim
(other workers; absolutes unquotable, paired only).

- H1 identity [VM EPYC-9D25 t1]: 0.6B check.py ALL PASS,
  gen_sha 6f9867799d6f all --vnni modes, f16 auto
  4a9dee8c4031, Paris all modes. Why: s686 patch is
  load-order/allocation only, proven exact in vnni;
  B-tile already exact (s697 KL 0.0).
- H2 RAM HWM [VM EPYC-9D25 t1]: auto Paris HWM
  <= ~730MB (s686 vnni measured 715-716MB, was 868MB
  pre-drop); guard override 800MB => portable-only,
  tensors=0, Paris PASS, HWM <= ~500MB. Why: same TU
  bytes 648,509,440, chunk scratch O(1024 rows).
- H3 paired speed [VM EPYC-9D25 t1]: harness paired
  auto/off pp128/gen128, 3 rounds: pp median >=1.8x,
  tg >=0.95x, A/A within 0.95-1.05 else inconclusive.
  Why: s686 paired pp 2.12x/tg 0.999x contended;
  B-tile only helps prefill vs lane16, auto/off here
  is TU-vs-portable so similar magnitude expected.
- H4 1.7B/4B transfer: NOT runnable (files absent,
  no downloads). Expected when present: auto Paris
  within MemAvailable via guard (4B TU ~4.03GB or
  portable ~2.82GB, never both), B-tile pp gain
  direction as s697. Recorded blocked, not claimed.

## Results [VM EPYC-9D25 t1, contended]

Build 1,088,816 B (/tmp/btile-s710/engine_btile).
- check.py ALL PASS: gen_sha 6f9867799d6f all five
  modes, f16 auto 4a9dee8c4031, Paris all modes,
  tensors=197 bytes=648,509,440.
- Auto Paris HWM 716,268KB, end RSS 659,272KB
  (s686 vnni: 715-716MB; pre-drop 868MB). all-mode
  HWM 706,244KB. Explicit prefill/decode modes keep
  portable+TU (HWM ~1.147GB) — guard is auto-only,
  as s686 designed.
- Guard override 800MB: guard=portable-only,
  tensors=0, Paris PASS, HWM 477,064KB
  (guard-800mb.txt).
- Harness manifest/result/raw, 3 rounds paired
  auto/off pp128/gen128 [VM EPYC-9D25 t1 contended]:
  pp paired median 2.7232x (auto med 63.96, off
  21.93 tok/s, A/A 1.0274), tg paired 1.4678x
  (18.45 vs 12.47, A/A 1.0080), identity_ok.
  Absolutes unquotable (contention).
- 1.7B/4B legs NOT run: GGUFs absent on disk
  (only 0.6B sha256 ac2d9771...d524a), downloads
  forbidden this lane. Remaining gate: with files
  present (pins s167 b139949c..., s168 f6f85177...),
  auto Paris within MemAvailable + paired pp/dec
  [VM host t1] for 1.7B and 4B. Row stays doing.

## Hypotheses checked

- H1 held: check.py ALL PASS, gen_sha pins exact.
- H2 held: auto HWM 716MB <= ~730MB; guard HWM
  477MB <= ~500MB, portable-only Paris PASS.
- H3 held: pp 2.72x >= 1.8, tg 1.47x >= 0.95,
  A/A 1.027/1.008 inside 0.95-1.05.
- H4 blocked as priced: 1.7B/4B files absent;
  mechanism verified at 0.6B, big-model legs owed.
