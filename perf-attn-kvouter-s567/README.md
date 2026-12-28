# perf-attn-kvouter-s567 — attn kvouter quiet pp512 (s567)

Owed closure rerun from s464 (`perf-attn-slab-s464/`): engine-level
A ship vs B kvouter at pp512 was inconclusive there (VM saturated,
loadavg 1m up to 10.32, A pp median 7.42 vs 58.48 quiet s411,
paired B/A spread 102%), while the s464 microbench bounded B
attn-neutral (paired speedup 1.0049/1.0926 vs A2 control
1.0213/1.0133, mins ~parity) and s502 found kv-outer parity order
never helps. s567 is the quiet paired engine rerun s464 owed.
Disjoint dir; no shipped dirs touched, no promotion (Jon's call),
no downloads, no VNNI.

## Arms

- **A ship**: `engine-v19-kvauto/engine.rt` unmodified,
  sha256 `544fb7dfb174c3fe8b807cda1460bd64d64b338062841067551d1434ad6813e4`.
- **B kvouter**: `perf-attn-slab-s464/engine_kvouter.rt`,
  sha256 `30e3096748dd32bafbe3d6b10ee332f42a87fb0b4aa77a2138d57c0b893017f1`.
  Diff vs A is exactly the `attn_prefill_pair` loop swap
  (`kv` outer, `t` inner; 20 diff lines, inner body identical),
  re-verified by diff before this write-up. One kv head's K+V
  slab (512 KiB at ctx512 f32) stays L2-resident across the
  64-token chunk instead of 8 slabs (~4 MiB) rotating; cost is
  q_c/attn_c re-streamed per kv.
- **A2 control**: A binary again, third rotation slot. Same-binary
  paired ratio A2/A is the noise floor any B/A claim must clear
  (s464 engine run had no such control; its micro did).

## Method [VM t1]

Qwen3-0.6B Q4_K_M (`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`),
pp512 ids = `bench-pp512/ids_pp512.txt` (sha256
`4ac063a4d7ae5ca6ea6d028f27e4af7400f5453cb05e25f66592ad33ba07f941`),
`--gen 32 --prefill orig-drop --chunk 64`, default KV f32,
`taskset -c 3`, 5 rounds, A/B/A2 rotation-interleaved same
session, loadavg + steal recorded per run. Verify first per
binary (not in ratios): Q1 Paris and pp128 gen128 gen_sha
`6f9867799d6f`. Bench gen_sha single-valued across arms
(expected `d58d6e2e9553` from s411/s464), fallback=0,
prefill_tokens=512, rc=0.

Quiet protocol: after verify, poll loadavg every 20 s for up to
360 s waiting for 1m < 1.5 (s464's owed-quiet definition) before
starting rounds; record the wait and the load trace either way.
If the window never opens, rounds still run (paired ratios +
A2 control are the claim) but the result is labelled NOT quiet
and no quiet-gate claim is made. Wave36 siblings share this VM
(loadavg 1m 8.06 at write-up, 2026-12-28 05:50 IST), so a
non-quiet window is the expected case, not a surprise.

Attn share: ~18% of pp512 (s464 estimate). A ±3% attn effect is
±~0.6% pp — under any plausible engine noise floor. The only
engine-level outcomes this rerun can honestly produce are
(a) B clears the 1.02 candidate gate with control+spread
support (would contradict the micro bound), or (b) B/A and
B/A2 both sit at ~1.00 with a tight control, closing kvouter
as neutral at engine level, or (c) noise wins again and the
micro bound remains the verdict of record.

Gate (pre-registered): B is a promotion *candidate* only if
exact (H1) AND paired pp medians B/A >= 1.02 AND B/A2 >= 1.02
AND A2/A within 0.98–1.02 AND B/A paired spread <= 10% [VM t1].
Neutral closure: B/A and B/A2 medians both within 0.99–1.01
with A2/A within 0.98–1.02. Anything else: inconclusive at
engine level, micro bound stands, no further rerun owed
without a genuinely quiet machine. No promotion from this row
regardless (Jon's call).

## Hypotheses

Written and committed before any s567 build/run (Jon rule 12):

- H1 exactness [VM t1]: both binaries Q1 Paris, pp128 gen_sha
  `6f9867799d6f`, pp512 gen_sha single-valued (`d58d6e2e9553`
  expected), fallback=0, prefill_tokens=512, rc=0 all runs.
  Why: loop swap only; per-head arithmetic/order unchanged
  (already exact in s464 engine + micro, bad_bits=0).
- H2 quiet/level [VM t1]: the 360 s wait does NOT reach
  loadavg 1m < 1.5 (wave36 parallel agents; 8.06 at write-up),
  and A pp512 median lands 7–45 tok/s, below the 58.48 quiet
  s411 level. If load does drop <1.5, A median 50–65 instead.
  Absolutes are window-bound either way; paired ratios quoted.
- H3 B kvouter [VM t1]: paired pp B/A median 0.985–1.015 and
  B/A2 median 0.985–1.015. Why: s464 micro attn-neutral ±~3%
  at ~18% attn share => pp ±~0.6%; s464 least-contended engine
  round B/A was 0.9831; s502 kv-outer order never helped.
  The 1.02 candidate gate is expected to FAIL.
- H4 control [VM t1]: paired pp A2/A median 0.97–1.03. Why:
  same binary, rotation-interleaved; s464 micro A2/A was
  1.0213/1.0133. If outside 0.98–1.02, any B/A deviation
  smaller than |A2/A − 1| is inconclusive by the gate above.
- H5 spread [VM t1]: paired pp B/A spread (max−min)/median
  10–60% — better than s464's 102% only if load eases, still
  far above the ~1% effect size. Spread alone does not decide;
  the gate's median+control conditions do. If spread >60%,
  even neutral closure is not claimed from engine data.
- H6 decode [VM t1]: paired decode (gen32) B/A and A2/A
  medians within 0.95–1.05. Why: decode code untouched by
  the loop swap; short sample + contention is the noise risk.

## Hypotheses (v2 retry, committed before retry build/run)

Run1 aborted by OOM: verify A+B passed (Paris, pp128 sha
`6f9867799d6f` both), quiet-wait 360 s never reached load<1.5
(load 1m 8.51→12.90 peak), r1 A completed pp 4.24 tok/s
gen_sha `d58d6e2e9553`, then r1 B / r1 A2 / r2 B all rc=-9
(SIGKILL) with >=7 sibling engines (~850 MiB RSS each) on the
8 GiB VM; run stopped by hand during r2 A2. Evidence:
`run1.log`, `run1_r*.txt`. No speed claim from run1.

Retry (`run2.py`, same binaries/ids/arms/rounds/order, verify
not repeated — same binary sha256s already verified): before
each bench run, wait until MemAvailable >= 2000 MiB (engine
peak ~857 MiB), polling 15 s, max 1200 s per run; record wait,
MemAvailable and loadavg per run. CPU contention remains;
paired ratios + A2 control remain the claim, NOT quiet.

- H7 retry completion [VM t1]: all 15 runs rc=0, gen_sha
  single-valued `d58d6e2e9553`, fallback=0, tokens=512.
  Why: memory gate removes the OOM-kill mechanism; exactness
  already held in run1 verify + r1 A.
- H3/H4/H5/H6 predictions above apply unchanged to the retry
  paired medians/spreads. H2 is already settled by run1
  (not quiet; A level far below 58.48) and is not re-predicted.

## Hypotheses (v3 retry, committed before retry run)

Run2 also OOM-killed: memory gate passed at MemAvailable
2146 MiB, then sibling engines starting after the gate drove
r1 A to rc=-9 at 104.6 s (load 12.32 at start; 8 sibling
engines counted after). A start-of-run memory check cannot
hold against later arrivals. Evidence: `run2.log`,
`run2_r1p1_A.txt`, `results2.json`.

Retry3 (`run3.py`, same binaries/arms/rounds): per-run gate
MemAvailable >= 3000 MiB AND sibling engine processes <= 3,
poll 20 s; first gate up to 1800 s, later gates 900 s. Gate
timeout = stop, outcome (c) inconclusive at engine level,
micro bound stands, no further rerun owed without a quiet
machine. This is the last retry in this row.

- H8 gate [VM t1]: the strict gate opens within 1800 s.
  Why: wave36 sibling benches are finite; load already fell
  16.51→4.75 between run1 and run2 aftermath. Risk: parent
  spawns further waves, keeping siblings >3 indefinitely.
- H7 (completion/exactness) and H3/H4/H5/H6 apply unchanged
  if the gate opens and all 15 runs complete.

## Hypotheses checked

Three attempts [VM t1] 2026-12-28 05:51–06:59 IST, all on the
wave36-shared VM (4 vCPU, 8 GiB). Run1: verify A+B passed,
quiet-wait 360 s never reached load<1.5 (8.51→12.90 peak),
r1 A pp 4.24 exact, then B/A2/B rc=-9 OOM. Run2: memory gate
passed at 2146 MiB, r1 A rc=-9 anyway (siblings arriving after
the gate). Run3: strict gate opened at 1740.7 s (avail
3081 MiB, siblings 3; trace avail 181–3790 MiB, siblings 3–13,
load1 1.51–15.66), 8/15 runs completed rc=0 exact
(pp by round A 11.24/30.24/19.06, B 16.69/20.28,
A2 19.37/21.13/29.91 tok/s; load_before 5.93→3.10), then the
r3 B gate timed out at 900.1 s: MemAvailable 641–2583 MiB
never reached 3000 MiB even as load1 fell 3.13→0.14 and
siblings fell to 0 — CPU went quiet, memory never did
(engine peak hwm ~959 MiB vs ~0.8 GiB available at the end).
Complete-round paired pp: r1 B/A 1.4849, B/A2 0.8616,
A2/A 1.7233; r2 B/A 0.6706, B/A2 0.9598, A2/A 0.6987.
The same-binary control swinging 0.70–1.72 across rounds is
the measurement: contention trend within each round swamps
the ~1% effect size by two orders of magnitude.

| # | predicted [VM t1] | measured | verdict | changes |
|---|---|---|---|---|
| H1 | Paris + pp128 `6f9867799d6f` + pp512 sha single, fallback=0 | verify both exact; all 9 completed pp512 runs (run1 r1 A + run3 8) sha `d58d6e2e9553`, fallback=0, tokens=512, rc=0 | held | kvouter exact in-engine, reconfirmed |
| H2 | quiet wait fails, A pp median 7–45 | wait failed (load peak 12.90); run3 partial A median 19.06 (n=3), run1 A 4.24 | held | absolutes window-bound, as predicted |
| H3 | B/A and B/A2 pp medians 0.985–1.015, gate 1.02 fails | complete rounds B/A 1.4849/0.6706, B/A2 0.8616/0.9598; no valid 5-round median | inconclusive | gate NOT met (no candidate claim possible); micro bound unchanged |
| H4 | A2/A pp median 0.97–1.03 | rounds 1.7233/0.6987 | failed | control noise >> effect; any B/A reading from this VM window is void |
| H5 | B/A paired spread 10–60%; >60% no neutral closure | 2-round spread ~81% of midpoint | failed | neutral closure NOT claimed from engine data |
| H6 | decode B/A, A2/A within 0.95–1.05 | tg B/A 1.1712/0.6650, A2/A 1.7335/0.9756 | failed | decode untouched; pure contention artefact |
| H7 | retry all 15 rc=0 exact | run2 rc=-9; run3 8/15 rc=0 then gate timeout | failed | OOM/memory is the binding constraint, not CPU alone |
| H8 | strict gate opens within 1800 s | opened at 1740.7 s | held (barely) | gate works but per-run re-gating still starves mid-bench |

## Verdict: PARKED — gate not met, engine speed inconclusive, micro bound stands

Exactness: held everywhere it could be measured. Speed: no
engine-level verdict is obtainable on this VM while sibling
waves run — three attempts, two OOM-killed, one gate-starved,
same-binary control swinging ±70%. This is outcome (c) from
the pre-registered gate: inconclusive at engine level, no
further rerun owed without a genuinely quiet machine (both
CPU and memory; load<1.5 alone is not sufficient — run3's
final gate had load 0.14 and still could not start).
Kvouter remains attn-neutral per the s464 microbench
(paired 1.0049/1.0926 vs A2 ctrl 1.0213/1.0133, mins parity;
pp effect <~0.6%, far under the 1.02 candidate gate) and
s502 (kv-outer order never helps). Do not integrate; no
promotion candidate. If Jon wants engine-level closure, it
needs a dedicated/quiet window (single agent, MemAvailable
>3 GiB sustained) — the committed `run3.py` does it in
~5 rounds once the gate opens. Evidence: `run1.log`,
`run2.log`, `run3.log`, `results2.json`, `results3.json`,
`summary3.txt`, `run{1,2,3}_r*.txt`, `run_verify_*.txt`,
`build.log`. Binaries were in `/tmp/s567/` (ship sha256
`e0da4865…`, kvouter `7dff65bb…`).
