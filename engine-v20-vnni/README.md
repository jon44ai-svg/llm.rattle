# engine-v20-vnni (SHIPPED, s416 decode+prefill)

**Shipped engine** (promoted 2026-12-28 10:44 IST, s416, Jon).
Previous shipped `engine-v19-kvauto-decode2` = rollback pointer.
**Foreign TU UNPROVED** (oracle/ASan-tested, not machine-proved).
Evidence [GH Actions t1] runs 52243628725 + 52248069045: paired
vs kvauto pp 2.2151x / decode 0.9854x, identity PASS.
Base: `engine-v19-kvauto-decode2` + foreign-C VNNI decode
TU (`vnni_decode.c/.h`, 209 lines, copied from
`perf-vnni-decode/`, UNPROVED — Jo approved foreign-C
2026-12-28). `--vnni auto|off|prefill|decode|all`, default auto
(measured decode dispatch, below); falls back per-tensor
to portable when CPU/shape unsupported, off never
builds/calls the TU paths. Prefill wiring below.
Build: `build.sh` (rattle bodies/object/imports + cc image
+ `rattle link --image`).

## Hypotheses

- H1 identity [VM t1]: `--vnni off` and `--vnni auto`
  pp128/gen128 gen_sha both `6f9867799d6f`; Paris correct
  both; f16 auto `4a9dee8c4031`.
- H2 decode [VM t1]: paired auto/off decode median
  1.20–1.35x (design c_step_est 0.74 minus ABI/scratch
  copy; contended absolutes unquotable, paired only).
- H3 prefill [VM t1]: paired pp median 0.97–1.03x
  (prefill path untouched; only load-time repack added).
- H4 load: auto load_s higher than off (extra decode+
  repack of every decode tensor, ~1.417x layout bytes
  coexisting with repack store); no gate, record only.

## Hypotheses checked

- H1 held: check.py ALL PASS [VM t1] — off/auto
  gen_sha `6f9867799d6f`, f16 auto `4a9dee8c4031`,
  Paris both, auto tensors=197 bytes=648,509,440.
  Two exactness fixes vs prototype: TU compiled
  `-ffp-contract=off -march=x86-64-v2` (prototype flags;
  FMA contraction broke ids) and Q6 epilogue association
  `(ad*d)*S` to match repack kernel (prototype had
  `ad*(d*S)`).
- H2 held (contended): paired auto/off decode median
  **1.214x** [VM t1], range 1.149–1.851, 7 AB/BA rounds
  pp128/gen128, loadavg ~1.1–2.0 (sibling lane);
  absolutes unquotable (off med 25.28, auto 29.72
  tok/s), paired median is the claim. Quiet rerun owed.
- H3 inconclusive: pp paired median 1.051x range
  0.929–1.610 — steal noise; prefill path untouched by
  construction.
- H4 held: load_s median auto 4.67 vs off 1.95
  (contended); RSS end ~1.11 GB auto vs ~0.47 GB off
  (TU layout coexists with repack store).
- Build 1,000,624 B; 3 simplify notes via object
  pipeline (attn f16/simd, quantize_block_scalar) vs 1
  via `rattle build` — pipeline difference, note only.

## Prefill wiring (s416, this lane)

Route T>=4 multi-token matmat in `matmat_any` to
`vnni_prefill_matmat` on the SAME handle/layout as decode
(one repack copy; struct unified, pad scratch added).
ActsT transposed to qs[T][cols]/ad[T][blocks] scratch.
`--vnni off` never calls either TU. TU compiled
`-ffp-contract=off`; Q6 epilogue association `(ad*d)*S`
matched to engine (prefill TU had `ad*(d*S)`).

## Hypotheses (prefill wiring, before runs)

- H5 identity [VM t1]: off/auto gen_sha `6f9867799d6f`,
  f16 auto `4a9dee8c4031`, Paris both, check.py ALL PASS.
  Why: integer S/M exact, epilogue order pinned.
- H6 prefill [VM t1 contended]: paired auto/off pp median
  1.30–2.20x. Why: matmat ~80% of pp (s410), TU 2.2x its
  own B=1 lane form at T=128, minus ActsT transpose copy.
- H7 decode [VM t1 contended]: paired auto/off dec median
  1.15–1.35x (decode TU unchanged from decode lane 1.214x).
- H8 load/RSS: auto load/RSS ~decode-lane values (shared
  handle, no second 648MB copy); record only.

## Hypotheses checked (prefill wiring)

- H5 held: check.py ALL PASS [VM t1] — off/auto gen_sha
  `6f9867799d6f`, f16 auto `4a9dee8c4031`, Paris both,
  tensors=197 bytes=648,509,440 (unchanged: shared handle).
  Build 1,042,576 B, same 3 simplify notes.
- H6 failed high: paired auto/off pp median **2.267x**
  [VM t1 contended], range 2.080–2.366, 7 AB/BA rounds
  pp128/gen128, loadavg ~2.0; absolutes unquotable
  (off med 33.21, auto 75.32 tok/s). Portable matmat was
  slower vs TU than the 80%-share model assumed.
- H7 held: paired dec median **1.223x** [VM t1 contended],
  range 1.115–1.703 (off med 17.78, auto 21.74 tok/s).
- H8 held: RSS auto ~1.11GB / off ~0.47GB as decode lane;
  load_s medians auto 6.51 vs off 2.03 contended.
- `build-actions.sh` added (bench slot convention,
  CANDIDATE_OUT/CANDIDATE_DIR/RATTLE_ROOT), verified
  locally producing identical-size binary. Quiet/Actions
  bench owed before promotion claim.

## Memory/load lane (s416) hypotheses

- H5 breakdown [VM]: RSS auto-off ~ TU bytes 648.5MB;
  portable repack store retained for prefill matmat +
  embed, TU for decode — neither droppable without
  prefill-on-TU layout (sibling lane). Peak RSS stays
  ~1.11GB in this lane; claim is breakdown, not drop.
- H6 load [VM]: vnni_build_one scalar decode is serial
  while repack uses load_threads; parallel row ranges
  cut vnni build time >=2x at load_threads=4, gen_sha
  unchanged 6f9867799d6f, check.py PASS.

## Memory/load checked [VM, contended]

- H5 held: portable repack 457,668,608 B (prefill
  matmat + embed) + TU 648,509,440 B (decode) =
  1.106GB; RSS end auto ~1.11-1.15GB vs off ~0.47GB,
  HWM 1.162GB. No arena (repack mode streams, orig
  dropped per tensor). Neither store droppable in this
  lane: prefill routing reads portable, decode reads
  TU, embed reads portable wout. Real RSS cut =
  prefill-on-TU layout then drop portable (-458MB,
  RSS ~0.65GB) — sibling prefill lane, not done here.
  TU w is unpacked u8 rows*cols; nibble-packing it
  would need in-kernel unpack, unpriced.
- H6 failed on this VM: parallel row decode by
  load_threads implemented (disjoint ranges, vnni_s
  banner added) but vnni_s lt1 2.30/2.54 vs lt4
  2.09/2.81 contended — 1.5-CPU quota + serial TU
  create (validation scan + 4B-lane transpose memcpy
  in C) dominate. Kept: exact, helps unquota'd hosts;
  next load lever is parallel/SIMD TU create.
- Gates: check.py ALL PASS, gen_sha 6f9867799d6f
  off/auto, f16 4a9dee8c4031, Paris both.

## RSS lane (s416) hypotheses (before runs)

- H9 identity [VM t1]: dropping portable repack for
  VNNI-served tensors keeps off/auto gen_sha
  `6f9867799d6f`, f16 auto `4a9dee8c4031`, Paris both,
  check.py ALL PASS. Embed row served from TU layout
  with portable expression/order.
- H10 RSS [VM t1]: auto RSS ~0.65GB (TU 648.5MB +
  KV/acts/tokenizer), down from ~1.11GB; off ~0.47GB
  unchanged. Portable bytes retained only for tensors
  where VNNI build fell back (expect 0 here).
- H11 speed [VM t1 contended]: paired auto/off pp/dec
  no regression vs wiring lane (pp ~2.27x, dec ~1.22x
  medians); load_s auto drops (no portable repack of
  VNNI tensors).

## RSS lane checked [VM t1]

- H9 held: check.py ALL PASS — off/auto gen_sha
  `6f9867799d6f`, f16 auto `4a9dee8c4031`, Paris both.
  Embed (tied wout; untied emb also TU-built) served by
  new `vnni_embed_row`; portable repack only for
  VNNI-fallback tensors (auto here: q4=q6=fallback=0,
  repacked_bytes=0, resident=648,509,440).
- H10 held: RSS end auto 662,628 KB (~0.66GB, HWM
  715,492 KB from create scratch) vs off 469,816 KB;
  was ~1.11GB auto. Remaining portable bytes: 0.
- H11 held/no regression: paired auto/off pp median
  **3.079x** range 2.600–3.505, dec **1.214x** range
  1.178–1.611, 7 AB/BA pp128/gen128 [VM t1 contended,
  loadavg 1.08→0.82]; absolutes unquotable. Load
  median auto 2.20s vs off 1.82s contended (TU create
  dominates; portable repack saved but not visible).
- Build 1,047,792 B, same 3 simplify notes.

## Decode-transfer dispatch (s416, hypotheses before runs)

Actions run 52243628725 [GH Actions t1]: vnni pp/ggml
0.858, dec/ggml 0.651, vnni/decode2 dec ~0.84 — decode TU
loses there while VM paired dec auto/off was 1.214x.
Measured dispatch: `--vnni auto|off|prefill|decode|all`;
auto micro-benchmarks decode TU vs portable at load
(bounded interleaved reps on wout + layer0 gate), picks
faster decode, prefill VNNI always on in auto.

- H12 identity [VM t1]: gen_sha `6f9867799d6f` in all
  five modes, Paris all, check.py ALL PASS. Why: both
  decode paths exact, routing only selects path.
- H13 dispatch [VM t1]: auto picks decode=vnni on this
  VM (paired dec 1.214x prior) and prints bench ns +
  choice; bounded added load <1s.
- H14 RSS [VM]: auto+TU-wins drops portable store after
  bench, RSS ~0.66GB as all; portable-wins (expected
  [GH Actions]) keeps both stores ~1.11GB — price of
  hybrid decode+prefill. prefill/decode modes likewise
  keep both; all ~0.66GB, off ~0.47GB.
- H15 speed [VM t1 contended]: auto paired vs off pp/dec
  no regression vs all (pp ~3.08x, dec ~1.21x medians
  prior lane); prefill mode dec ~off, decode mode pp ~off.

## Decode-transfer checked [VM t1 contended]

- H12 held: check.py ALL PASS — gen_sha `6f9867799d6f`
  all five modes, Paris all, f16 auto `4a9dee8c4031`.
- H13 held: auto chose decode=vnni; vnni_bench wout TU
  18.0ms vs portable 44.4ms (3 reps), gate 2.31 vs
  4.07ms (24 reps), bench_s=0.085 bounded.
- H14 held: RSS end auto 662,468KB (HWM 867,604KB peak
  with representative portable copies), all 662,500KB,
  prefill 1,107,912KB, decode 1,111,960KB, off
  469,924KB. Auto portable-win keeps both ~1.11GB.
- H15 held: paired auto/off pp median **2.207x** range
  2.027-2.556, dec **1.218x** range 0.913-1.732, 7 AB/BA
  pp128/gen128, loadavg 2.16->1.72; absolutes
  unquotable. Load median auto 2.63 vs off 1.49s
  (representative repack + TU build, contended).
- Build 1,048,352 B, same 3 simplify notes. Actions
  rerun owed: auto should pick portable decode there
  (dec ~0.84x decode2 prior), keeping pp VNNI.

## Auto RAM lane (s686)

Streamed TU build (1024-row chunks, shell+fill_rows ABI),
representative dispatch bench before remaining TU build
(portable reps dropped on TU win), auto RAM guard vs
MemAvailable (portable-only when TU doesn't fit; TU-only
when both stores together don't fit). Evidence +
hypotheses checked: `auto-ram-s686/README.md` — check.py
ALL PASS gen_sha `6f9867799d6f`, auto HWM ~716MB (was
868MB) [VM EPYC-9D25 t1 contended]; 4B Paris/ggml gate
still owed (4B GGUF not on disk that night).
