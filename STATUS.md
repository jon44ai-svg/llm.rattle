# STATUS — llm.rattle

## 2026-12-28 00:52 IST baseline bench (s455, Quill)

- Main at bench: `7882706` (PR #236). Stale `~/workspace/llm.rattle`
  synced to origin/main; 19 preserved files in
  `~/workspace/llm-rattle-stale-backup-20261228/` (sha256 manifest).
- Shipped engine: `engine-v19-kvauto`, default `--kv f32`,
  gen_sha `6f9867799d6f`, Paris correct.
- Bench `bench-fair6/` [VM t1] pp128/decode medians: A kvauto
  65.75/30.55, B engine-v19 65.84/29.41, C ggml b13368
  120.17/39.50 tok/s. Paired A/C 0.5382 pp / 0.7734 decode;
  A/B 0.9952 / 0.9958. Loadavg 1m 2.54→1.48 during rounds:
  quote paired ratios, absolutes steal-affected.
- Hypotheses pre-registered and checked in `bench-fair6/README.md`.
- Overnight shift continues to 07:30 IST wrap for Jewel (s454 08:00
  bench is Jewel's). Hard gates: no VNNI foreign-C, no Qwen
  3.5/3.8/4 downloads, no s155/s175/s196/s209, no promotion.

## 2026-12-28 01:35 IST decode2 candidate (s457)
`engine-v19-kvauto-decode2` paired vs shipped [VM t1] quiet:
decode **1.0639x**, prefill 0.9825x, gen_sha identical, Paris.
Promotion candidate — Jon's call, not shipped. `archive/bench-decode2/`.
Wave1+2 landed/parked: see board (s407/s423 parked quiet gates,
s411 pp512 A/C 0.5227, s419 null, s424 prefix 4.97x contended,
s425 NO-GO curve, s430 KL 0.0498, s435 577/578, s449 26/26,
s452 RSS orig 873MiB vs repack 513MiB contended pp).

## 2026-12-28 06:50 IST wrap (Quill -> Jewel)
- Shipped unchanged: `engine-v19-kvauto` f32 gen_sha `6f9867799d6f`,
  f16 `4a9dee8c4031`, Paris. No promotion tonight (Jon's call).
- Baseline bench-fair6 [VM t1]: A kvauto pp128 65.75 / dec 30.55,
  B v19 65.84/29.41, C ggml 120.17/39.50; paired A/C 0.5382/0.7734.
  North star NOT reached (ggml ~1.86x pp / 1.29x dec paired inverse).
- Strongest candidate: decode2 dec 1.0639x / pp 0.9825x paired quiet
  [VM t1], exact gen_sha (s457, checklist s547). Others parked:
  tokenizer-fix 578/578, session prefix reuse, threaded t2,
  kvwrite f16 (confirm DiD ~1.0 s572 - exclude), q8transpose,
  ropehoist, embedcache, q8tail, K-head hybrid.
- Board at wrap: 559 done / 94 todo / 0 doing / 6 blocked
  (s38 s42 s155 s175 s196 s209). Refills: s459-s559, s560-s659.
  s454 08:00 bench is Jewel's - untouched.
- PRs landed overnight #241-#286 (wave PRs, CI green each merge;
  #237/#252 closed superseded). Main green at wrap PR merge.
- Sync: stale repo synced to origin/main, backup
  `~/workspace/llm-rattle-stale-backup-20261228/MANIFEST.md`.
- Parked doing->todo at wrap (quiet/OOM/inconclusive, evidence in
  worktree branches): s561 s562 s566 s567 s569 s575 s581 s583.
  Must-not-merge without re-check: those branches + any candidate
  engine dirs (promotion = Jon). No VNNI, no Qwen3.5/3.8/4
  downloads, no s155/s175/s196/s209, no DigitalOcean, proofs
  not weakened. Hypotheses before/checked on every experiment;
  contended absolutes not quotable, paired ratios only.
- Estimate vs actual: bench target 00:46 actual 00:50; shift
  planned to 07:30, wrap landed ~06:50-07:10 to leave Jewel
  clean main; ~180 rows done tonight vs 64 todo at start
  (refills added 201 rows).

## 2026-12-28 08:06 IST promotion: decode2 shipped (s660, Quill)
- Jon decided 08:06 IST: "Promote engine-v19-kvauto-decode2 as
  shipped". Pointer flip only (s547 checklist §2), no extra
  transform stacked, flags unchanged (`--kv f32|f16|auto`,
  default f32, auto T=4096).
- Pre-promotion main `c4b7b66` (wrap PR #287). Evidence s457
  quiet paired [VM t1]: decode **1.0639x** / pp **0.9825x** vs
  previous shipped kvauto (medians shipped pp 67.80/dec 31.90,
  decode2 pp 66.43/dec 33.74 tok/s), gen_sha `6f9867799d6f`
  identical, Paris true. Shipped headline stays those paired
  ratios; s660 runs are identity gates, not new benches.
- Previous shipped `engine-v19-kvauto` (s428) = rollback
  pointer; reverting the promotion PR restores it, gen_sha
  identical either way.

- s660 completion: PR #288 merged, main `6755d80`, CI green
  (python/unproved/proof-suites; proved skipped by design).
  Merged-main verify [VM t1]: Paris correct, pp128/gen128
  gen_sha f32/auto `6f9867799d6f`, f16 `4a9dee8c4031`.
  Hypotheses HP1-HP5 held (checklist). Colab end-to-end
  PENDING: MCP auth HTTP 401 2026-12-28, tunnel route
  forbidden (google.com subdomain); no [Colab tN] numbers.
  Shipped = `engine-v19-kvauto-decode2`, decode +6.4% /
  pp -1.8% paired [VM t1] s457, flags unchanged.

## 2026-12-28 08:21 IST s454 Actions bench (Jewel)
- Jon 08:08: pull, bench newest vs kvauto vs v19 vs ggml on
  GitHub Actions. Main pulled `83ceeed` (decode2 shipped s660);
  no plain Actions bench workflow existed, added `bench.yml` +
  `bench-actions/` via PR #290 (CI green, merged `3297af3`),
  hypotheses pre-registered before dispatch.
- Run 52238223158 success [GH Actions t1] EPYC 9V45 AVX-512,
  7 rounds interleaved, loadavg 0.44->1.00, gates PASS
  (Paris x3, gen_sha `6f9867799d6f` every engine run).
  Medians pp/dec tok/s: decode2 118.34/49.60, kvauto
  118.40/44.15, v19 117.06/43.48, ggml b13368 247.80/64.54.
  Paired decode2/ggml 0.4776/0.7663, kvauto/ggml 0.4780/0.6831,
  decode2/kvauto 1.0025/1.1218, kvauto/v19 1.0121/1.0185.
- North star NOT reached [GH Actions t1] (ggml ~2.09x pp /
  ~1.30x dec vs decode2 paired inverse). Absolutes not
  comparable to bench-fair6 [VM t1]; pp ratio vs ggml lower
  here (AVX-512 ggml backend, machine caveat), decode2 decode
  gain over kvauto larger here (+12.2% paired) than [VM t1]
  s457 (+6.4%). Detail: `bench-actions/README.md`.

## s416 vnni Actions bench 2026-12-28

Run 52243628725 success [GH Actions t1] main `0d3e538`:
vnni pp/dec 166.62/33.83, decode2 92.12/40.41, kvauto
93.14/34.62, v19 91.27/34.14, ggml 193.20/51.59 tok/s.
vnni/ggml paired pp 0.8584 dec 0.6512; vnni/kvauto pp 1.7834
dec 0.9712. Identity PASS gen_sha `6f9867799d6f` Paris all.
Prefill hypothesis held, decode hypothesis failed on Actions
runner. No promotion; s416 doing until Jo promotion call.

s416 rerun 52248069045 [GH Actions t1 Intel Xeon]: vnni-auto pp/dec 170.54/23.68, paired vs kvauto 2.2151/0.9854, vs ggml 0.6686/1.097, identity PASS. Portable-decode dispatch consistent. No promotion.

## 2026-12-28 10:44 IST promotion: engine-v20-vnni shipped (s416, Jon)

- Jon decided 10:44 IST: "Promote engine-v20-vnni to shipped".
  Pointer flip only. Shipped = `engine-v20-vnni`, default
  `--vnni auto` (measured decode dispatch), `--vnni off`
  bit-identical. Foreign-C VNNI decode/prefill TUs **UNPROVED**
  (oracle/ASan-tested, not machine-proved; Jo approved
  foreign-C 2026-12-28 08:29 IST; daily upstream Rattle
  VNNI/CPUID check set — TU deletable when upstream lands).
- Evidence [GH Actions t1] runs 52243628725 + 52248069045:
  paired vs kvauto pp **2.2151x** / decode **0.9854x**,
  identity PASS gen_sha `6f9867799d6f`, Paris all arms.
  Runner variance dominates ggml ratios; paired vs kvauto is
  the quotable claim.
- Rollback pointer: `engine-v19-kvauto-decode2` (s660);
  reverting the promotion PR restores it, gen_sha identical.

## 2026-12-28 ~17:00 IST Colab e2e decode2 (s672, closes s660)

- Via colaboratory.googleapis.com MCP proxy only (no google.com
  subdomains). CPU STANDARD, Xeon @2.20GHz 2 vCPU/12 GiB, no VNNI.
  Notebook main 375f6d1, ENGINE_DIR overridden to
  engine-v19-kvauto-decode2 (shipped now engine-v20-vnni).
- Paris PASS; gen_sha f32/auto `6f9867799d6f`, f16
  `4a9dee8c4031` [Colab t1]. Medians orig pp128 32.51 / decode
  12.52, repack 28.04 / 12.82 tok/s [Colab t1], 5 rounds.
  Engine-only, no ggml ratio. Detail docs/colab-decode2-e2e-s672.md.
- Notebook bugs found: cell11 zero-simplify assert (decode2 has
  1 allowed note), cell17 roofline taskset -c 3 invalid on
  2-vCPU runtime; both pass adapted. Runtime left alive for Jon.
- s674 decode glue candidate `engine-v20-decodeglue/` (copy of
  shipped v20, candidate only, NO promotion): Q8K-direct TU
  matvec (no alloc/copy/bsum-recompute), broadcast acts (no
  ab prep), fused argmax under VNNI decode. Identity ALL PASS
  gen_sha 6f9867799d6f; paired [VM t1 contended] dec median
  1.1228/1.1590, pp 0.9917/0.9919 vs shipped v20 auto;
  magnitude inconclusive (s673 glue share 2.21%), quiet
  rerun owed. Notebook-sync owed (Colab worker).

## 2026-12-28 evening IST W-next waves 1-2 wrap (s679, Quill)

- Shipped unchanged: `engine-v20-vnni` (s416, Jon), `--vnni auto`,
  gen_sha f32 `6f9867799d6f` / f16 `4a9dee8c4031`, rollback
  decode2. No promotion, no new speed claim in this entry;
  contended paired ratios below are direction-only, absolutes
  unquotable. Notebooks untouched (Colab worker owns sync).
- Prune (Jo-approved): 34 merge + 22 kill closed as
  duplicate/killed, not implemented; s284 closed (s285 rejected
  4-accumulator speed, single acc saturates [GH Actions t1]).
- Profile s673 [VM t1 contended, shares only]: pp128 TU 70.46%,
  residue 29.54% (actT+quant 11.45%, attn 7.80%); decode TU body
  86.17%, glue+prep 2.21% (<3% kill line standalone), attn
  7.64%, head 22.74%. Verdict: diet CONTINUE quant-first, glue
  STOP standalone.
- Prefilldiet s675 candidate: identity exact; paired pp128
  1.0767x [VM t1 contended], decode noise. Decodeglue s674
  candidate: identity exact; paired decode medians
  1.1228/1.1590 [VM t1 contended], magnitude inconclusive
  vs s673 2.21% glue share. Combined residue s678
  (`engine-v20-residue/`, s675+s674): identity exact, paired
  pooled pp 1.1662 / decode 1.1563 [VM t1 contended],
  magnitude inconclusive. (Fusion merge d5bfaeb dropped s678
  README/results/kanban lines; restored byte-identical from
  c9dc164 in this wrap.)
- Dispatchshape s676 candidate: portable decode ~1.25x TU
  streaming on current VM; paired candidate/shipped-auto
  decode 1.0009, pp 0.9921 [VM t1 contended-ish load1
  1.14-1.48]; shipped coin TU-flipped 3/7. TU micros
  s676/s677 [VM t1 contended, micro only]: B8/B4 tile
  aggregate 1.53-1.71x vs spilling B16, g4 row-group
  interleave 1.20-1.24x exploratory; acc/jpar and B16-fix
  forms killed. No engine change from micros yet.
- KL: s630 root = our SIMD QK-dot reorder (-46% KL when attn
  exact) + ggml FA/f16-KV interaction, VNNI innocent; s639
  f16 KV cost real, not negligible (KL mean 0.0631, flips
  5/32), name it wherever `--kv auto` is documented; attn
  default flip is Jon's decision. Verify c(k) s671: gate
  c(4)<=2.2 FAIL decisive (c4 3.537), k3 sweet spot
  alpha* 0.359; quiet rerun before any draft spend.
- Micros: s561 Q6 R8 fallback confirmed, s562 chunk128
  inconclusive, s583 real-Q8 fallback validated (slot =
  portable arm), s581 parked quiet-owed.
- Threading: s590/s591 t2 inconclusive-quiet (pin starvation
  voids ratios), s595 wake quota-dominated, s596 logits
  range-split exact, beats full pool under quota [VM t2].
- Fusion: s587 fusionw2 candidate exact, paired inconclusive
  [VM t1 contended]; s605 guard fence exact, s606 kill
  (priced null), s607 denom bundle hygiene, no standalone
  claim.
- Session/load: s612 session prefix exact continuation,
  T3 prefill paired 4.69x [VM t1 contended]; s652 mmap
  zero-copy view exact, s530 NO-GO stands; s653 parallel
  load confirmed (t2/t1 0.795 load_s), no cap change.
- Candidates parked (none shipped): `engine-v20-residue/`
  (strongest, s678), `engine-v20-prefilldiet/` s675,
  `engine-v20-decodeglue/` s674, `engine-v20-dispatchshape/`
  s676, `engine-v20-fusionw2/` s587, `session-prefix-s612/`,
  TU B8/B4 + g4 engine candidate (not built), Q8 slot s583.
- Gates owed before any promotion packet: quiet/Actions
  s648 fair suite (denominator; not yet run), KL parity,
  notebook sync (Colab worker), Jon promotion decision.
- Must-not-merge: candidate dirs as shipped / stacked without
  the gates above; s581 and s567 (both inconclusive,
  quiet-owed; s567 kvouter exact but speed unmeasured).
- Estimate vs actual: board 571 done / 92 todo / 1 doing /
  6 blocked at wave start -> 653/18/0/6 at main `62db78e`
  (~82 rows closed across 2 waves, incl. 56 prune closures;
  new rows s671-s678), 655/18/0/6 after this wrap restores
  s678 and closes s679. Todo 18 > 10, no refill (rule 7).

## 2026-12-28 ~20:30 IST Qwen3-1.7B validated (s167, Quill)

- Jon lifted model-download gate 20:08 IST. Downloaded
  unsloth Qwen3-1.7B Q4_K_M to VM
  `~/workspace/models/Qwen3-1.7B-Q4_K_M.gguf`
  (not committed): 1,107,409,472 B, sha256
  `b139949c...f181897` exact vs HF LFS oid (pin
  re-verified via HF API before download).
- Arch from GGUF: H=2048 L=28 NQ=16 NKV=8 D=128
  I=6144 ctx=40960 vocab=151936 tied, 310 tensors
  (F32 113/Q4_K 168/Q6_K 29). Shipped
  `engine-v20-vnni` loads unmodified, Paris correct
  `--vnni auto` (decode dispatch=portable, prefill
  VNNI), auto/off gen_sha identical `7398e12e9589`
  pp128/gen128. No engine change.
- Bench [VM t1] pp128/gen128 5 AB/BA interleaved vs
  ggml b13368: engine medians pp 35.98 / dec 12.07,
  ggml 41.80 / 15.61 tok/s; paired engine/ggml pp
  **0.8696**, decode **0.7744**. Loadavg fell
  16.13->1.84 (balloon deflate), quote paired.
  North star not reached on 1.7B. Auto RSS ~3.15 GB
  (TU+portable both resident, portable decode won);
  `--vnni off` RSS 1.31 GB, pp ~19.85 single-run.
- Hypotheses pre-registered + checked in
  `models-qwen3-1p7b/README.md` (H4 pp failed high,
  H6 RSS failed high, rest held). Notebook rule 11:
  no change (default model/method unchanged).

## 2026-12-28 evening IST later-Qwen identification (s442, Quill)

- Jon lifted download gate 20:08 IST. HF: Qwen3.5/Qwen3.8/Qwen4
  GGUFs all exist. Write-up + hypotheses + identification table:
  `models-later-qwen/README.md`.
- Qwen3.5-0.8B Q4_K_M (unsloth, 532,517,120 B, sha256 bd258782 =
  LFS oid) in `~/workspace/models/`: arch qwen35, 24 layers hybrid,
  ggml b13368 Paris ✓, pp128 95.54 / tg128 23.93 [VM t1 contended];
  s106 validator rejects Q5_K fence; shipped engine refuses
  (generic header error).
- Qwen4-35B-A3B Q4_K_M (ggml-org split, 32,897,838,496 B total —
  not ~20 GB; PLE table 11.52 GB IQ4_NL): shard 1 sha-verified,
  full metadata + 882-tensor inventory validated from headers
  (qwen4exp, 40 layers, experts 256/8, hc 4/256, indexer 4x128
  top_k 2048, PLE layer 1). Shards 2/3 downloading detached
  resumable (`~/workspace/models/qwen4-download.log`); VM egress
  ~1.2–2.4 MB/s aggregate = multi-hour. s442 blocked on that, NOT
  done; no ggml load attempted (RAM gate).
- New gated rows s680–s684 (real-file loader fences, hybrid trunk
  candidate, Qwen3.8 header ID, Qwen4 ggml load after sha).
  Notebook unchanged (rule 11: shipped bench method/model same).
## 2026-12-28 evening IST s648 fair suite [GH Actions t1] (Quill)
- Jon approved 20:06 IST. Run 52355110766 on main `52518fc`
  (PR #360 harness+hypotheses merged CI-green before dispatch),
  Xeon 6975P-C, avx512_vnni present, dispatch vnni/vnni,
  loadavg 0.71->1.04, 7 interleaved rounds, A/A held.
- pp128 medians: v20 167.63 pp/21.65 dec, residue
  175.66/22.17, ggml 246.56/20.35 tok/s [GH Actions t1].
  Paired residue/v20 pp **1.0446** / dec **1.0182**;
  v20/ggml 0.6793/1.0555; residue/ggml 0.7130/1.0785.
  ctx512 decode v20/ggml 1.3338, residue/ggml 1.3657;
  longgen decode residue/ggml 1.2138. Identity exact,
  Paris true. Hypotheses H1/H2/H3/H6 held, H4/H5 failed
  (prefill ratio decays with length; ggml decode decays
  with depth, engine does not). Detail `bench-s648/`.
- **Residue promotion gate PASS** (pp>=1.03, dec>=1.00,
  identity+A/A); north-star >=1.05 both vs ggml NOT met
  (prefill 0.713). Promotion Jon's call, KL parity owed.
  Shipped unchanged `engine-v20-vnni`.
## 2026-12-28 night IST s685 KL parity gate [VM t1] (Quill)
- Jon held residue promotion pending KL parity (21:21 IST).
  s630/s639 harness widened 32 alice pos, residue vs shipped
  v20 vs ggml b13368. Residue logits BITWISE == v20 every
  arm (direct KL 0.0, flips 0, max diff 0.0). KL(ggml-default
  || ours f32 simd) 0.0501 both, top20 17.78, flips 4/32;
  KL(ggml f32KV+FAoff || ours) 0.0302 both. f16-KV cost
  KL 0.0631 flips 5/32 both (s639 reproduced). Hypotheses
  H1/H2/H4/H5 held, H3 half-failed (exact advantage vs
  ggml-default only; 32-pos f32KV+FAoff exact 0.0312 worse
  than simd 0.0302), H6/H7 failed (attn exact/w speed
  median decode 0.47x/0.73x simd contended — no cheap
  exact-order default; flip recommended against, Jon's call).
- **KL parity PASS** vs pre-registered line; residue
  promotion-ready on quality+speed (s648). No promotion,
  no default flips. Detail `quality-kl-residue-s685/`.
  Shipped unchanged `engine-v20-vnni`.

## 2026-12-28 evening IST s168 Qwen3-4B Q4_K_M (Quill)
- Downloaded pinned unsloth/Qwen3-4B-GGUF rev
  `22c9fc8a` single-stream resumable, 2,497,281,312 B,
  sha256 `f6f85177...5813a` exact; GGUF 398 tensors,
  H2560 L36 NQ32 NKV8 D128 I9728 V151936 tied.
  Chunk/.part leftovers removed (broker queue hook).
- Shipped `engine-v20-vnni --vnni off` Paris PASS,
  RSS 2.79 GB; `--vnni auto` OOM-killed rc -9 at RSS
  4.30 GB (portable 2.82 GB + TU ~4.0 GB peak > RAM).
  No loader fix needed; follow-up s686 auto-RAM/quiet.
- Bench [VM t1 contended] pp128/gen128 off vs ggml
  b13368, RAM gate per leg: 2 paired rounds, pp ratio
  0.384, decode 0.736; round-2 ggml leg aborted after
  VM restart (MemAvailable 1.27 GB < 3.571 GB gate).
  Detail `models-qwen3-4b/README.md`.

## 2026-12-28 21:51 IST promotion: engine-v20-residue shipped (s687, Quill)
- Jon decided 21:51 IST: "Promote engine-v20-residue as
  shipped" after s648 + s685. Pointer flip only; shipped =
  `engine-v20-residue`, rollback `engine-v20-vnni`, default
  `--kv f32`, `--vnni auto`, attn default NOT flipped
  (attn-exact 0.47x decode [VM t1 contended], s685).
- Evidence: s648 [GH Actions t1 Xeon 6975P-C] paired
  residue/v20 pp128 pp 1.0446x / decode 1.0182x,
  residue/ggml 0.7130/1.0785, identity exact, A/A held;
  s685 [VM t1] logits bitwise == v20, direct KL 0.0.
- Verification s687 [VM t1]: residue check.py ALL PASS,
  gen_sha f32/auto `6f9867799d6f` all --vnni modes, f16
  `4a9dee8c4031`, Paris correct. Hypotheses HP1-HP4 in
  `docs/PROMOTION-RESIDUE-S687.md`. Rollback = revert
  promotion PR.

## 2026-12-28 23:07 IST Colab e2e: engine-v20-residue (s688, Quill)
- Fresh free CPU runtime via googleapis MCP only, left
  alive (session s688-residue); Xeon @2.20GHz 2 vCPU
  12 GiB, AVX2/FMA, no VNNI. Notebook defaults (shipped
  residue) on main 8862979, hashes/clones pinned ok.
- Cell 11 FAILS as written for shipped residue: plain
  rattle build cannot link foreign-C VNNI TUs
  (vnni_decode_supported undefined). Adapted via engine
  build.sh: 1,094,960 B, 3 simplify notes. Notebook
  build cell needs foreign-TU fix (rule 11 debt).
- Paris PASS [Colab t1]; bench medians orig pp128
  21.62/decode 12.59, repack 27.98/12.07 tok/s
  [Colab t1], gen_sha 6f9867799d6f all runs; f16
  4a9dee8c4031, auto 6f9867799d6f. No ggml ratio.
  Hypotheses checked in docs/colab-residue-e2e-s688.md
  (H1 failed as written, H2 held, H3 half-failed).

## 2026-12-29 01:39 IST s699 reprofile + s709 diet2 parked (Quill)
- s699 shipped-residue partition [VM t1 contended, shares
  only, pooled n=16]: prefill TU 71.05%, attn 9.90%,
  quant 7.13%, transpose 3.37%, qk 3.33%, silu 3.15%
  (pool 13.23%); decode TU 85.40% (head-argmax 19.32%),
  attn 10.53%, glue 0.21%. Sums 99.95-99.99, gen_sha
  `6f9867799d6f` all runs. `profile-residue-s699/`.
- s708 priced only: head pool 19.32% decode, s581 quiet
  gate unmet, no dispatch change.
- s709 exact diet2: identity ALL PASS; paired
  [GH Actions t1 run 52409406042, 9 rounds] pp 1.0150 /
  decode 0.9987, A/A 0.9931/0.9924 — below 1.02 gate,
  PARKED standalone, stack candidate with s697.
  No promotion. `diet2-s709/`, PR #389.

## 2026-12-29 ~03:00 IST s707 phone pack + s680/s681 fences (Quill)
- s707 prep DONE (s209 execution still Jon device time, row
  untouched): `phone-pack-s707/` hash-pinned pack (10 files)
  tying s553/s554/s555/s180/NEON to shipped residue gen_sha
  `6f9867799d6f`, stepped ~15 min ggml-only run sheet,
  idempotent stage, noexec refuse, bench-manifest/1 template
  [phone t4]. Gate PASS [VM t1]; no [phone] number claimed.
- s680/s681 metadata fences DONE (downloads paused, s682/s684
  untouched): validators resurrected from archive (import path
  was broken), real Qwen3.5-0.8B header accepts kernel_missing
  (Q5_K,Q8_0); Qwen3.8-27B 65L inventory accepts kernel_missing
  (IQ3_S,IQ4_NL,IQ4_XS,Q3_K,Q5_K,Q8_0); Qwen4 882-tensor split
  inventory accepts kernel_missing (BF16,IQ4_NL,Q8_0), lone
  shard rejects named incomplete. Suites 12/12 + 54/54 +
  fixture gate PASS [VM t1, metadata only]. No engine claim.

## 2026-12-29 04:45 IST RunPod slot3 final + promotion PARK (s702/s703, Quill)

- Exactly-3 RunPod budget spent, all inconclusive A/A>3%
  numbers not quotable: slot1 cpu3c ~$0.010, slot2 cpu5c
  52429290924 ~$0.069, slot3 cpu5c t1 stack vs residue vs
  ggml 52432006176 ~$0.106 (preflight clean, section
  noisy, pod deleted + cleanup success). Total ~$0.185.
  No retry/4th. Detail
  `bench-runpod/runs/2026-12-29-52432006176/README.md`.
- Promotion s703 PARKED for Jon, no pointer flip: shipped
  stays `engine-v20-residue`. Stack identity/KL0 exact,
  [GH Actions t1] AMD pp128 1.2032, Xeon pp 0.968-0.982
  pre-vendor-cap decode pass; pp gate AMD-conditional
  (reprio#4), no clean AMD RunPod confirmation, gate not
  redefined. Packet `docs/PROMOTION-STACK-S703-PACKET.md`;
  notebook unchanged (shipped engine unchanged).
- Notice-grep bug (`::notice title=` dropped) fixed +
  regression test, bench-runpod tests 17/17.

## 2026-12-29 ~04:50 IST reprioritization #5 + wrap prep (s711, Quill)

- Checkpoint 5/5, pulled forward from ~07:00 on the
  slot-3 verdict (PR #411, main `f5c8eb8`). Exactly-3
  RunPod budget spent, all inconclusive A/A >3%,
  numbers not quotable, total ~$0.185, no 4th;
  promotion s703 PARKED, packet
  `docs/PROMOTION-STACK-S703-PACKET.md`, shipped
  `engine-v20-residue` unchanged, notebook unchanged.
- Stack evidence on record: identity/KL exact
  [VM t1] (gen_sha `6f9867799d6f`, KL 0.0);
  [GH Actions t1] AMD pp128 1.2032, Xeon pp
  0.954-0.982 pre-vendor-cap, tg 1.0026/1.0030.
  North star NOT reached (residue/ggml s648
  [GH Actions t1] pp 0.7130 / decode 1.0785).
- Board 686 done / 22 todo / 2 doing / 6 blocked
  (716 unique) at `f5c8eb8`; todo >10, no rule-7
  refill. s711 closes with this checkpoint
  (687/22/1/6; s696 stale duplicate doing remains
  for its finisher). Blocked 6 dispositions in
  plan Reprioritization #5, none unblocked by
  assertion.
- Jon morning order: (1) promotion decision —
  ship stack on Actions AMD evidence / hold for
  clean AMD paired run / park stack, FMA garnish
  s715 + denom-fuse as separate sub-decisions;
  (2) s708 via s581 quiet >=1.03 else kill;
  (3) s716 long-ctx f16 cvtph/guardless (semantics
  call Jon's); (4) s710 vendor-cap transfer
  1.7B/4B + s686 auto-RAM. No new paid compute,
  no downloads, no flip overnight. Detail:
  `docs/overnight-2026-12-29-plan.md`
  Reprioritization #5.

## 2026-12-30 s720 clean AMD paired bench (Quill)

- Jon B + go-ahead 12:20 IST. Run 52730361234
  [GH Actions AMD AMD EPYC 9V45 96-Core Processor t1]
  rounds 9, dispatch 1/6, identity exact both arms.
  Speed gate NOT PASS: tg128 0.9832 <0.99 (A/A IQR
  0.0153), tg512 1.0059; pp128 1.1902 / pp512 1.1472
  inconclusive A/A IQR 0.0301/0.0348 >0.03. No flip,
  shipped `engine-v20-residue`. Detail
  `bench-stack-amd/README.md`, packet addendum.
  Promotion call back to Jon (park vs fresh
  pre-registered replication).

## 2026-12-30 s721 AMD replication (Quill)
Run 52823347692 [GH Actions AMD EPYC 7763 t1] rounds15:
pp128 1.0158 / pp512 1.0194 FAIL pp gate (A/A clean),
tg128 1.0027 / tg512 1.0017 pass, identity exact.
Combined s720+s721 pre-registered rule NOT PASS.
No flip; shipped engine-v20-residue. B-tile pp gain is
host-generation dependent (9V45/9V74 yes, 7763 ~no).

## 2026-12-30 README Speed refresh + ELI15 status (docs only)

- README `Speed` now reports the shipped `engine-v20-residue`
  vs ggml [GH Actions t1] Xeon 6975P-C suite (`bench-s648/`,
  run 52355110766): paired prefill 0.7130 pp128 / 0.6275 pp512
  / 0.5651 pp1024, decode 1.0785 tg128 (0.9795 after pp512,
  0.8587 after pp1024), 1.3657 ctx512, 1.2138 longgen. Previous
  engine-v17 [VM t1] table kept as History with the EPYC-9D64 ->
  7D13 host-change caveat (s695) and the s717 host-CPU label rule.
- Stack paragraph updated to s720/s721 NOT PASS (EPYC 9V45 pp
  1.1902/1.1472 inconclusive A/A IQR>3%, tg128 0.9832 fail;
  EPYC 7763 pp 1.0158/1.0194 fail, tg pass; combined rule NOT
  PASS; host-generation dependent gain; no flip; call back to Jon).
- Added `STATUS-ELI15.md`: plain-English status (no shorthand;
  only basic terms like prefill/decode/CPU/GPU/threads), linked
  from README top. No engine, bench, kanban row, gate or proof
  changes.

## 2026-12-31 00:52 IST Qwen4 wave 1 synthetic support (s723-s728, Quill)

- Jon 00:34 IST authorized implementation after pricing; 00:39 IST
  chose B1 resume VM shard download for real-35B Paris (separate
  foreground task, manifest c51f43fd87d9eb68 shards 2+3, sha256-gated;
  no real load before that signal).
- Merged on green: #424 claims s723-s730, #427 plan/pricing
  docs/qwen4-support-plan.md, #426 split-GGUF mmap resolver
  loader-qwen4-split/ (15/15, real 882 inventory), #431 kernels
  kernels-qwen4/ Q8_0/BF16/IQ4_NL exact 25/25 (bench absolutes
  contention-noted [VM Xeon-8321HC t1], quiet re-bench s734),
  #432 engine-qwen4/ Rattle trunk synthetic (HC/delta-net/QSA/PLE/
  MoE, gen exact, max|dlogit| 6.9e-6, prefill==decode bitwise),
  #433 qwen4-synth-gate/ fixture+reference. Integration s728:
  cross-lane candidate on gate fixture exact both prompts
  max|dlogit| 9.6e-6, prefill==decode bitwise; CI python job runs
  loader/kernels/gate checks; build.sh path fix.
- Finding: llama.cpp b13368 runs the synthetic fixture but greedy
  diverges from s115 reference once QSA top-k binds (dense variant
  agrees 15/16) — QSA selection semantics unresolved, row s733.
  Synthetic pass is NOT real-model support; no Qwen4 speed claim.
- Shipped engine-v20-residue untouched (empty diff vs dd075e6,
  notebooks untouched); identity gen_sha 6f9867799d6f unchanged by
  construction + CI unproved builds green on every PR.
- Estimate vs actual: tier A priced 900-2,300 Quill agent-min;
  actual ~120 agent-min wall ~35 min (00:35-01:10 IST) — s115/s681/
  engine-synth assets reused, lanes parallel. Tier B/C/D estimates
  unchanged until real-file divergence hunt prices them.

## 2026-12-31 s731/s732 host-generation dispatch (Quill)
Candidate engine-v20-stack-gen (B-tile cap Zen4/Zen5
only, Zen3/Intel/unknown lane16) merged PR #425/#429;
identity/KL exact both forced paths, tests 24/24.
Zen5 [GH Actions AMD EPYC 9V45 Zen5 t1] run
52855754336: pp128 1.1784 + tg512 0.9925 PASS clean,
pp512/tg128 A/A-inconclusive => INCONCLUSIVE.
Zen3 [GH Actions AMD EPYC 7763 Zen3 t1] run
52856067850: no-regression PASS clean shapes.
Zen4 not drawn. Park promotion; Zen5 replication +
Zen4 draw or waiver = Jon call. No flip, shipped
engine-v20-residue. Detail bench-host-gen/README.md.
## 2026-12-30 23:33 UTC (2026-12-31 01:33 IST) hermes rat10 batch (s581 s708 s420 s567 s617 s598 s610 s619 s597 s611)

Hermes claimed 10 open rows (PR #430) and closed all 10; shipped
`engine-v20-residue` and defaults untouched, no promotion, no RunPod
spend, no new model download (pinned Qwen3-0.6B Q4_K_M only).

- **s581** Q6 roofline stage2, Actions rerun (PR #434 manifest, #439
  results/board) — run 52856284274 [GH Actions INTEL-R t1, Xeon
  Platinum 8573C], 5 rounds: micro `perf-vnni-decode` exact bad=0 all
  10 sessions, `c_matvec` med **0.714** [0.705..0.719] (H2 held);
  shipped residue `--vnni auto/off` paired decode **1.1028x**
  [1.0927..1.1148] >=1.03 gate, prefill **3.0298x** [3.0038..3.0416]
  (above predicted band), A/A 1.0021/0.9988, gen_sha `6f9867799d6f`
  every run, Paris clean. All H1-H4 held -> s708 gate passed.
- **s708** head-Q6 dispatch candidate (PR #440 candidate, #444
  results) — 3-way merge base vnni / ours residue / theirs s676
  dispatchshape, 0 conflicts, diff vs residue = dispatch hunks only;
  run 52858011162 [GH Actions EPYC-7763 t1], 9 rounds: paired
  candidate/shipped decode **0.9943x** [0.9838..1.0023] < 1.02 gate
  (H2 parity prediction held, gate NOT PASS), prefill 1.0256x
  (observed, not attributed), A/A 0.9995/0.9944, gen_sha
  `6f9867799d6f` every run. Closed per kill line: keep shipped
  dispatch, candidate not promoted, shipped pointer unchanged.
- **s420** long-ctx KV-f16 ctx4096, Actions rerun (PR #436 manifest,
  #443 results) — run 52857150213 [GH Actions EPYC-7763 t1],
  2 rounds: f32 decode med 9.88, f16 7.775 -> paired **0.7879x**
  [0.7527..0.8231]; H2 **FAILED** (predicted 0.90-1.25 positive):
  shipped shift-trick f16 is memory-only at ctx4096 here (~21%
  slower decode; prefill raw-log ratio ~0.716). RSS raw-log hwm
  delta -458,756/-458,804 KiB (~-448 MiB) matches formula; gen_sha
  `d58d6e2e9553` every run both arms; A/A 1.0015. s231's ctx4096
  direction does not carry; s716's ctx4096 f16 >=1.05 gate is not
  met by shipped widening (cvtph/guardless would need ~1.33x over
  shipped f16); auto T=4096 is a RAM policy, not a speed win on
  this host. No default change.
- **Six priced closures** (PR #438, write-up
  `pricing-hermes-rat10/README.md`): s567 kvouter (s714 bound pp128
  <=1.0030 vs gate 1.02; s464 micro attn-neutral; no rerun), s617
  cvtph (f32 stratum 1.000x; live part superseded by s716), s619 kv
  block layout (design-closed; DEAD #14 + s486 loop-order rejected
  -25..-60% streaming), s600 qk ss parallel (s699 qk 3.33% pp /
  1.27% dec -> deletion ceilings 1.0345/1.0129; t1 1.000; threading
  belongs to s704), s611 q8tail (s500 candidate dec 0.6745x f16,
  prefill 0.5892x, dnll +0.0094; P6-05 kill line -> bytes-only park,
  flag-only + Jon gating), s597 prefill tile partition (s468
  exactness-cleared but portable tiles never run on VNNI auto path:
  `matmat_any` t%32==0 + vnni_pre_ok min_t=4 -> TU; 1.000x; fallback
  host question left open).
- **Two priced closures addendum** (PR #441, write-up
  `pricing-hermes-rat10-2/README.md`): s598 decode attn partition
  (structural 1.000x at t1; threading form belongs to s704, still
  blocked), s610 f16 K-head hybrid (s499 proxy KL 0.47/0.46x
  all-f16 at head128, +3.125% bytes; P6-03 speed H neutral vs f16;
  no f16head flag in engine -> 1.000x at shipped f32 default; new
  approximate KV flag is Jon's call).
- Board at close: 713 done / 13 todo / 7 blocked / 2 doing
  (Quill's Qwen4 wave doing) at `ca54cdf`; todo >10, no rule-7
  refill. Ritual note: hermes PAT lacks workflow scope, so Actions
  dispatches reused `.github/workflows/bench-s648.yml` at throwaway
  refs (`hermes/s581-run`, `hermes/s420-run`, `hermes/s708-run`)
  with a manifest override; workflows unchanged and refs not merged.
