# engine-v20-dispatchshape (CANDIDATE, s676 P2-03)

Candidate only, NO promotion (Jon's call). Disjoint copy of
shipped `engine-v20-vnni` (origin/main a06513e) changing only
the `--vnni auto` decode dispatch decision. Foreign TU
UNPROVED, unchanged. No notebook/Colab change in this lane.

## Problem (s673 evidence)

Shipped auto dispatch benches 2 tensors (wout Q6 head x3
reps, layer0 gate Q4 x24 reps), sums times
(`tu1+tu2 < po1+po2`), and that one coin routes all 197
decode tensors. Sum-of-times is steal-sensitive: one
preemption inside the TU reps flips the decision. s673
[VM t1, loadavg1m 2.3-4.5]: auto picked portable decode
7/10 runs on a machine where TU decode is the shipped
expectation (paired auto/off decode 1.214x at ship time);
micros lane saw 4/10 flips. A flipped run silently loses
the whole TU decode margin for the process lifetime.

## Design (P2-03, docs/plan-2026-12-28/02-decode.md)

Per-shape-class measured dispatch, 6 classes from layer0
representatives + head: head (wout, Q6 151936x1024),
gate/up (3072x1024), down (1024x3072), q (2048x1024),
k/v (1024x1024), o (1024x2048); type as loaded.
- Robust timing: interleaved AB/BA reps, per-rep timing,
  decision statistic = MIN per path (steal/preemption only
  adds time, so min is the steal-robust estimator; sum and
  median both absorb steal). 2 warmup reps per path.
  Reps scaled by class size (head 9, gate/down 25, q/o 41,
  k/v 61) keeping total bench_s <= ~0.25s quiet.
- Hysteresis (P2-03): class routes TU only if TU min wins
  by >=2% (`tu_min*100 <= po_min*98`), else portable.
  Near-parity classes prefer portable (truthful on
  EPYC-class machines where aggregate forced-VNNI was
  0.84x); clear-win classes are unaffected.
- Routing is per class (`vnni_dec` per tensor already
  supported): portable repack is built only for
  portable-routed classes + TU-unsupported fallbacks, so
  a mixed decision keeps both stores only where needed.
  Layer0 representative portable copies of TU-routed
  classes stay resident (6 tensors, head rep ~5MB);
  all-TU drops the whole representative store as before.
- Class table printed at load (`dispatch_class ...` lines
  + summary `decode_choice=vnni|portable|mixed`).
- No on-disk decision cache: a cached coin goes stale
  across machine/thermal/load regimes and the robust
  bench costs <=0.5s; revisit only if load_s gate fails.
- Non-auto modes (`off|prefill|decode|all`) unchanged.
  Prefill routing unchanged (TU in auto).

Known method limit (unchanged from shipped): small-class
reps repeat one tensor, so both paths run cache-warm,
unlike in-engine streaming over 197 tensors; ratios are
class-relative, not in-engine absolutes. Head reps stream
(~130MB TU layout) and are representative.

## Hypotheses

- H1 identity [VM t1]: check.py ALL PASS — all modes
  gen_sha `6f9867799d6f`, f16 auto `4a9dee8c4031`, Paris.
  Why: dispatch only chooses between two bit-identical
  decode paths; arithmetic untouched.
- H2 flip rate [VM t1, contended, load labelled]: shipped
  auto flips to portable in >=3/10 short auto runs under
  sibling load (s673: 7/10 at loadavg 2.3-4.5); candidate
  flips (any class portable, i.e. not all-TU) in ~0/10,
  gate <=1/10. Why: min-of-9..61 reps needs every TU rep
  stolen past a >=2%+true-margin (~10-25%) gap to flip,
  vs one stolen rep flipping the shipped sum.
- H3 paired decode [VM t1 contended]: candidate-auto /
  shipped-auto interleaved AB/BA pp128/gen128 decode
  median >=1.00 (expected 1.00 if shipped happens to pick
  TU every paired run; >1.00 in proportion to shipped
  flips, each flip costing ~0.82x decode). pp median
  ~1.00 (0.97-1.03; prefill path untouched, only load
  bench differs).
- H4 class table [VM t1]: all 6 classes pick TU with
  min-ratio (po_min/tu_min) >=1.02, head margin smaller
  than gate margin (Q6 TU byte inflation worst, P2-03).
  bench_s <=0.5s.
- H5 load/RSS [VM t1]: all-TU candidate resident_bytes
  ~= shipped all-TU (representative store dropped);
  load_s higher by the extra 4 representative repacks +
  longer bench, record only, gate bench_s<=0.5s (H4).

## v1 results + v2 hypotheses (before v2 runs)

v1 [VM t1, load1 2.75-7.82 flip / 0.93-5.10 paired]:
check.py ALL PASS (H1 held, incl. one auto=mixed run
gen_sha exact). Flip: shipped portable 7/10, candidate
mixed 9/10 -- H2 FAILED as stated, but every candidate
flip is head-only; gate/down/q/kv/o ratios stable
(median 1.67/1.21/1.69/1.64/1.26, 0/10 portable each).
Head ratio median 0.956 range 0.698-1.036 vs 1.428 in
load1=1.4 smoke. Root cause: portable head repack is
~5.2MB (L3 16MiB resident across reps) while TU head
layout ~130MB streams; repeated-rep bench biases
portable head, worse under bandwidth contention.
In-engine, 28 layers stream between head uses, so
portable head is not L3-resident there. Paired v1
pp median 0.937 / dec 0.917, ranges 0.69-1.09 /
0.76-1.15 -- steal-dominated, H3 inconclusive-to-failed,
absolutes unquotable at this load.
v2 fix: evict L3 (32MiB write-stream) before every timed
head rep, both paths, so head ratio is streaming-vs-
streaming like in-engine. Other classes unchanged
(both layouts cache-scale, ratios already stable).
- H2v2 flip [VM t1 contended, load labelled]: candidate
  all-TU >=9/10 (flip <=1/10); head ratio median >=1.10.
  Why: eviction removes the portable-cache bias; quiet
  streaming margin was 1.43 even biased.
- H3v2 paired [VM t1 contended]: cand/ship decode median
  >=1.00, pp ~1.00 (0.97-1.03 target; steal may widen).
- H4v2 bench_s: head evictions add 18x32MiB writes;
  bench_s <=0.5s quiet, record contended value.

## v2 results + v3 hypotheses (before v3 runs)

v2 [VM t1, load1 1.9-2.4 flip / 1.1-1.7 paired]:
check.py ALL PASS. Flip shipped 1/10, candidate 2/10
(head ratio med ~1.08 with eviction, range 0.948-1.137;
H2v2 near-held, head margin thin in bench). Paired pp
median 0.999 (H3v2 pp held), dec median 0.974 range
0.766-1.048 (failed/inconclusive). bench_s med 0.27
(H4v2 held).
Decisive side-finding: shipped auto-portable paired runs
decoded 32.9/32.0 tok/s vs TU-route ~25.5. Direct mode
A/B x3 [VM t1 load1 0.88-1.20, pp128/gen128]: all
(TU dec) 25.77/23.84/24.05, prefill (portable dec)
29.59/30.21/32.40, off 28.28/29.37/30.59, auto
(portable chosen 3/3) 31.67/31.87/33.08. Portable
decode is ~1.25x TU decode in-engine on this VM now;
the shipped head-dominated coin picks portable and is
RIGHT here. Cache-warm per-class ratios (TU 1.2-1.7x
small classes) do NOT transfer to streaming decode
over 197 tensors (TU layout bytes larger); v2 mixed
routing (TU small + portable head) decoded ~25.2,
i.e. per-shape cache-warm dispatch is harmful as-is.
v3 fix: evict L3 before every timed rep for ALL classes
(streaming-vs-streaming), reps 9/class (eviction cost),
hysteresis unchanged (TU only if wins >=2%).
- H2v3 flip [VM t1, load labelled]: candidate choice
  stable >=9/10 (same decode_choice; expect portable
  or portable-majority mixed on this VM), shipped flip
  rate recorded same session.
- H3v3 paired [VM t1]: cand/ship-auto decode median
  >=1.00, pp median 0.97-1.03. Why: both should route
  portable decode; candidate adds per-class truth.
- H4v3 class ratios: small-class evicted ratios drop
  toward/below 1.0 (vs 1.2-1.7 cache-warm); bench_s
  <=0.5s quiet-ish (54 rep-pairs, 108 evictions).

## Hypotheses checked

(pending v3 runs; v1/v2 checked above)
