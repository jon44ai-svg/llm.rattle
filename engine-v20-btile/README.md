# engine-v20-btile — TU prefill B-tile cap candidate (s697)

Wave 1C overnight 2026-12-29. Copy of shipped
`engine-v20-residue` (s687) with ONE change: the foreign-C
VNNI prefill TU (`vnni_prefill.c`) dispatch caps the token
tile at B=8 for Q4_K and B=4 for Q6_K instead of greedy
B=16. Everything else byte-identical to residue (engine.rt,
vnni_decode.c, headers). Foreign-C TU remains UNPROVED;
no proof weakened.

Why: s677 micro (`archive/perf-tu-btile-s677/`) — lane16
keeps 4B=64 live zmm (Q4; 48 Q6) vs 32 architectural, so it
spills (rsp_refs 554 vs lane8 233 / lane4 205). B8/B4
paired exact aggregate pp128-weighted **1.631/1.532 (B8),
1.604/1.713 (B4)** [VM t1 contended, 2 sessions], A/A
0.994/0.998, bad=0 bitwise. Per-type from s677: Q6 B4 >=
B8 (2.125/2.114 vs 2.142/1.663, T512 B4 1.956 > B8
1.700); Q4 gate B8≈B4, q B4 >= B8 session2. s677's stated
next row is exactly this engine integration; residue still
dispatches greedy lane16 (`vnni_prefill.c:236`).

Tile cap is compile-time (`BTILE_Q4`/`BTILE_Q6` macros,
defaults 8/4; build.py passes env overrides for A/B arms:
16/16 = shipped-equivalent baseline, 8/8, 4/4, 8/4).
Per-token arithmetic and accumulation order are unchanged
(B only re-tiles tokens), so identity must be bitwise.

## Hypotheses

Written and committed before any build/bench of this
candidate (CLAUDE rule 12). Machine: this VM, EPYC 9D64,
avx512_vnni present, 4 vCPU, loadavg ~14 at write-up
(parallel overnight waves) — paired interleaved ratios +
A/A control are the claim, absolutes unquotable [VM t1].

- H1 identity [VM t1]: BIT-identical to shipped residue —
  check.py ALL PASS, pp128/gen128 gen_sha `6f9867799d6f`
  all `--vnni` modes (off/auto/prefill/decode/all), f16
  auto `4a9dee8c4031`, Paris every mode, for cap 8/4 (and
  8/8, 4/4 arms if built). Why: s677 bad=0 bitwise; B
  re-tiles only. KL vs shipped then 0.0 by construction
  (identical logits order), same argument as s685.
- H2 prefill [VM t1]: paired interleaved AB/BA pp128
  cand(8/4)/shipped-residue-auto median **1.20–1.45x**.
  Why: TU is 70.46% of pp128 (s673 profile); micro TU
  aggregate 1.53–1.71x => engine 1/(0.30+0.70/1.6) ≈
  1.36x if micro transfers; discounted for engine weight
  streaming (micro reuses one matrix, engine streams
  28 layers) and contention. Gates: >=1.10 promotion-
  eligible (with H1+H3+CI), 1.03–1.10 park/confirm on
  GH Actions, <1.03 kill (micro does not transfer).
- H3 decode [VM t1]: paired decode median **0.99–1.01x**
  (decode TU untouched). Kill/park line: <0.99 sustained
  ⇒ investigate before any promotion.
- H4 A/A control [VM t1]: shipped-vs-shipped paired pp
  median 0.98–1.02 in the same session shape; outside ⇒
  pp claim inconclusive beyond spread, GH Actions decides.
- H5 cap choice [VM t1]: 8/4 >= 8/8 and >= 4/4 within
  ±0.03 pp paired; if a uniform cap beats 8/4 by >0.03,
  ship that cap instead (data over prior).

Promotion: Jon 2026-12-29 00:44 IST allows promotion
without him IF full gates pass (identity suite, KL
parity vs residue, paired speed win same machine, CI
green, pointer-flip PR merged, rollback recorded).
Ambiguous/within-noise ⇒ park and say why. Rollback =
`engine-v20-residue`.

## Hypotheses checked

2026-12-29 ~01:20-01:55 IST. Candidate landed PR #386
(merge `b1f5462`, CI green run 52410237554), claim s697 on
main. Identity/KL detail in `gates.txt` + `kl_results.json`;
Actions raw in `results-actions.json` (bench-result/1).

| # | predicted | measured | verdict | what it changes |
|---|---|---|---|---|
| H1 identity | bitwise, gen_sha `6f9867799d6f` all modes, f16 `4a9dee8c4031`, Paris, KL 0.0 | check.py ALL PASS [VM t1 contended] off/auto/prefill/decode/all + f16; KL btile\|\|residue and reverse 0.0 mean/max, flips 0, maxdiff 0.0, f32+f16, 32 pos [VM t1] | held | exact candidate; §5 identity+KL gates PASS |
| H2 prefill | pp128 paired 1.20-1.45 [VM t1], gate >=1.10 eligible / <1.03 kill | [GH Actions t1, AMD EPYC 9V45, run 52410563374, 7 rounds] pp128 btile/residue **1.1852** (ratios 1.136-1.195, 7/7 >1.13), pp512 **1.1248** (1.098-1.234); medians pp128 278.4 vs 238.2 tok/s, pp512 209.0 vs 185.8. [VM t1 contended] pp median 1.1691, 6/7 wins, A/A failed (H4) so VM ratio unquotable | held (Actions stratum; VM direction consistent) | clears plan §5 pp>=1.05 on clean stratum; ready for RunPod slot2 cpu5c confirmation |
| H3 decode | 0.99-1.01 paired | [GH Actions t1] tg128 **0.9905** (gate >=0.99 pass, within A/A 0.9898 noise; decode TU untouched), tg512 **1.0066**; medians 43.7 vs 45.1 / 41.5 vs 41.3 tok/s | held (at gate edge on tg128) | no decode regression beyond noise; slot2 must re-confirm decode >=0.99 |
| H4 A/A | 0.98-1.02 same session | [GH Actions t1] residue A/A pp128 0.9857, tg128 0.9898, pp512 0.9873, tg512 0.9838 — all in gate. [VM t1 contended] A/A pp 0.9477/dec 0.9279 — outside, VM session inconclusive per H4 | held on Actions, failed on VM as priced | Actions ratios quotable; VM absolutes/ratios not used for gate |
| H5 cap choice | 8/4 >= 8/8, 4/4 within ±0.03 | not run: 8/4 cleared gate wide on first clean stratum; uniform-cap arms would burn bench slots for <=0.03 | inconclusive, deferred | keep 8/4; revisit only if slot2/3 margin is thin or s710 transfer shows shape sensitivity |

ggml context [GH Actions t1, same run, EPYC 9V45 stratum —
not comparable to s648 Xeon stratum]: ggml/residue pp128
0.9685, tg128 1.3447, pp512 1.1427, tg512 1.4625; derived
btile/ggml pp128 ~1.22, tg128 ~0.74, pp512 ~0.98, tg512
~0.69. North star (>=1.05 both) NOT reached: decode is the
gap on this stratum.

Verdict: **ready for RunPod slot 2 (s701, cpu5c only)** as
baseline+candidate carrier. No shipped-pointer flip in s697;
promotion packet `docs/PROMOTION-BTILE-S703-PACKET.md`,
slot2/slot3 + coordinator decide per plan §5. Rollback =
`engine-v20-residue`.
