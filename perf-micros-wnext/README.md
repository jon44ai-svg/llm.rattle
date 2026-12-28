# perf-micros-wnext — s561 s581 s562 s583 retry on shipped v20

W-next micros (Jon defaults 2026-12-28). Shipped engine is now
`engine-v20-vnni` (foreign-C VNNI TU, UNPROVED, Jon-approved;
rollback decode2), so parked pre-VNNI rows are rebased: portable
Q6 paths are fallback (`--vnni off` / unsupported host), TU is
primary. No promotion, no downloads, proofs untouched.
Serial benches only, one at a time, `taskset -c 3` [VM t1];
each phase waits for loadavg1m<2 (max 600s) else runs labelled
paired-only/contended and absolutes are unquotable.
Model: local Qwen3-0.6B-Q4_K_M (pp128 ids shipped; pp512 =
pp128 ids repeated 4x, synthetic-repeat label) and pre-existing
local Qwen3-0.6B-Q8_0.gguf (s583, no download).

Prior evidence read first: s460 Q6 tile curve (CPU-time paired
vs R8: R16 1.0014, R4 1.0084, R2 1.0731, R1 1.0785 [VM t1];
wall inconclusive), s480 Q6 roofline (work-bound, cache/DRAM
1.38x, read/kernel 1.53x at DRAM [VM t1 contended]), s463 chunk
(pp128 paired 128/64 0.9525 contended/inconclusive), parked
`quill/s583` (synthetic all-Q8 exact, real Q8 load fallback=197
then OOM pre-gen under wave load), v20 README (auto/off pp
2.267x, decode 1.223x paired contended [VM t1]).

## Hypotheses

Written before any build/run in this dir (CLAUDE rule 12).

### s562 chunk64 vs128 pp512 (v20 auto, gen8, 7 AB/BA rounds)
- H562a identity [VM t1]: one gen_sha across all 14 runs.
  Why: chunk changes batching only, per-token arithmetic/order
  pinned (s463 identity at pp128).
- H562b pp paired chunk128/64 median 0.97–1.08 [VM t1].
  Why: TU matmat amortizes weight unpack over T (favours 128,
  unlike portable s463 0.9525), attention/ActsT stride cost at
  T=128 eats part; net near tie to small 128 win.
- H562c decode paired 0.97–1.03 [VM t1] (chunk is prefill-only;
  gen8 short, so this is also the noise control).
- Gate: chunk128 candidate only if exact and paired pp >1.02;
  else keep defaults (repack auto chunk128 / orig-drop 64).

### s561 Q6 tile R8 confirm quiet (rebased v20)
- H561a identity [VM t1]: pp128/gen128 gen_sha `6f9867799d6f`
  for `--vnni off` and `auto`. Why: shipped pin, TU epilogue
  order matched.
- H561b fallback price [VM t1]: paired auto/off pp median
  1.8–2.6, decode 1.10–1.35 (v20 lane 2.267/1.223 contended).
  Why: same TU, quieter window narrows spread, not level.
- H561c verdict form: if H561b holds, portable R8 tile is
  fallback-only on VNNI hosts; s460 plateau (R4/R16 within
  ~1% CPU of R8) + no R beating R8 => keep R8, close row as
  confirmed; a new R variant would need >1.02 paired on the
  fallback path AND a fallback-host denominator to matter.

### s581 Q6 roofline stage2 (v20 TU denominator)
- H581a micro [VM t1]: `perf-vnni-decode` bench oracle bad=0
  and foreign/rowlane c_matvec median 0.62–0.78 (s317 quiet
  0.694, foreign 28.8 GB/s TU-layout). Why: same TU/shapes;
  load gate may depress absolutes, ratio is the claim.
- H581b engine [VM t1]: paired auto/off decode 1.10–1.35
  (shared runs with s561). Why: Q6 logits+ffn_down are in TU;
  s480 work-bound verdict predicts ops/elem lever (VNNI)
  pays where bytes/block slimming could not.
- H581c decision: if H581a+b hold, Q6 next lever is NOT a
  portable kernel/layout (s480+s460 closed); remaining Q6
  headroom is TU-internal (multi-acc/epilogue) or dispatch,
  priced by c_matvec gap to read ceiling, not new portable work.

### s583 Q8 matvec integrate probe (rebased v20 slot)
- H583a v20 slot [VM t1]: shipped v20 rejects Q8_0 file by
  name (dispatches only Q4_K(12)/Q6_K(14)); integration slot
  is portable fallback (type-8 arm, fb-retained AoS, no TU
  handle) per parked quill/s583 form. Why: validate type_ok
  code-read; TU layout is Q4/Q6-only.
- H583b real-file gate [VM t1]: parked q8int binary (built
  from quill/s583 dir in /tmp, shipped dirs untouched) on
  real Q8_0: rc=0, fallback=197, Paris in gen20 text.
  Why: synthetic exact + real load already held; OOM was
  wave memory pressure, serial quiet run should fit (~0.7GB).
- H583c identity [VM t1]: real Q8 pp128/gen32 gen_sha equal
  chunk32 vs chunk128. Why: tlane prefill == decode epilogue
  order (parked H3, synthetic held).
- H583d no speed claim vs Q4_K_M (different quant/bytes;
  fb-retained AoS r1 kernel s482 ~9.9 Gelem/s [VM t1] stands).
  Gate: recommend candidate integration (not promotion) iff
  H583b+c hold; repack/SoA + TU Q8 are follow-ups for Jon.

## Run
    python3 bench.py all   # serial phases, writes results.json + phase logs

## Hypotheses checked

Method amendments (hypotheses untouched): load gate cap
600s->60s after s562 phase waited full 600s at load1=3.04
(sibling W-next lanes; absolutes unquotable throughout,
paired ratios only); engine prints no gen_sha, so gen_sha =
sha256(gen ids joined ",")[:12] per engine-v20-vnni/check.py;
s583 build needs both parked dirs archived (transform reads
../engine-v19-kvauto/engine.rt), first attempt rc=1 then fixed;
s581 decode retry 5 rounds gen64 added after first paired
decode contradicted prior lanes. Evidence: run.log, run2.log,
per-run s5*.txt, analysis.json, results.json.

| # | Predicted [VM t1] | Measured [VM t1 paired, contended] | Verdict |
|---|---|---|---|
| H562a | one gen_sha pp512/gen8 | `63db45683bfb` all 14 runs | held |
| H562b | pp128/64 0.97-1.08 | median **1.0245** range 0.9796-1.0996, 7 rounds, load1 ~3.0-3.9 | held (nominal >1.02 gate, range crosses 1.0) |
| H562c | dec 0.97-1.03 control | median 1.0338 range 0.9797-1.7028 (gen8) | failed — noise control, pp claim downgraded |
| H561a | gen_sha pin off+auto | `6f9867799d6f` all 10 pp128/gen128 runs | held |
| H561b | pp auto/off 1.8-2.6; dec 1.10-1.35 | pp median **1.8021** range 1.503-2.028; dec median **0.7614** range 0.616-1.109 | pp held at low edge; decode failed |
| H561c | keep R8, fallback-only | pp price + s460 plateau (R4 1.0084/R16 1.0014 CPU vs R8) | held — keep R8, close s561 |
| H581a | micro c 0.62-0.78, oracle 0 | oracle bad=0; c median 0.881 range 0.331-2.950, foreign 7.1 GB/s | failed/inconclusive — steal spread |
| H581b | dec auto/off 1.10-1.35 | gen128 median 0.7614; retry gen64 median 0.954 range 0.791-1.085, load1 3.3-4.3 | failed under contention |
| H581c | portable Q6 closed, TU-internal next | not established this run | inconclusive — park s581 quiet |
| H583a | v20 rejects Q8 by name | rc=1 "ggml type 8 ... Q4_K(12)/Q6_K(14) ... Q8_0/F16 unsupported" | held |
| H583b | real Q8 fallback=197 + Paris | rc=0 fallback=197 fb_bytes=633233408, "capital of France is **Paris**" | held |
| H583c | chunk32==128 gen_sha real Q8 | both `d90e47c2de8a` pp128/gen32 | held |
| H583d | no Q4 speed claim | none; Q8 absolutes contended (pp 9.90/dec 2.57 chunk128) unquotable | held |

Verdicts:
- s562: chunk128 nominally +2.45% pp512 paired [VM t1
  contended] but decode noise control failed and range
  crosses 1.0 — inconclusive candidate, defaults unchanged
  (repack auto already chunk128; orig-drop 64 unmoved).
  Quiet rerun only if a default change is ever proposed.
- s561: CONFIRMED keep portable Q6 R8. On v20 it is
  fallback-only for prefill (auto/off pp 1.80x paired);
  s460 curve shows no R beats R8. Closed.
- s581: PARKED quiet-owed. TU decode lost paired under
  sibling contention in both attempts (0.76/0.95 median)
  vs prior 1.22 contended / GH Actions evidence; dispatch
  bench itself flipped portable in 4/10 auto runs. Plausible
  mechanism: TU layout 648MB co-resident with 457MB repack
  (1.417x bytes) loses when bandwidth/cache is contended —
  hypothesis for quiet rerun, not a claim. Portable-Q6
  closure (s480/s460) stands; stage2 TU roofline undecided.
- s583: candidate integration form validated on real file
  (Paris + chunk identity + fallback=197); v20 slot =
  portable type-8 fallback arm, no TU handle. Recommend
  for Jon's promotion/integration call; repack/SoA and
  TU-Q8 follow-ups. No promotion done here.
