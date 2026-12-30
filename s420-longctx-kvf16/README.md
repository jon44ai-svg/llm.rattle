# s420-longctx-kvf16 — long-ctx KV-f16 idle bench, ctx4096 (s420, 2026-12-31)

Closure rerun owed since `archive/bench-s420-longctx-kvf16`
(2026-12-28): five consecutive ctx4096 attempts (s273/s290/s328/s336/
s420) were memory-blocked on the shared VM (the f32 arm predicted
~1,386,904 KiB RSS; the 1.59 GiB MemAvailable gate never opened,
peak sampled 1.12 GiB). The archived note's own next step:
"schedule this rerun on an idle VM or another machine, not during
parallel overnight waves". GH Actions runners are not memory-gated
(~16 GiB), so this row finally runs the paired ctx4096 ladder on a
labelled runner, shipped `engine-v20-residue`, no engine change.

Scope this run: decode (tg) stratum at ctx4096 f32 vs f16, which is
the s716 gate stratum and the s420 question. Prefill is not a
separate shape in this harness run (one metric per shape; duplicating
every ctx4096 process for a prefill shape would double a ~3-5 min/run
ladder past the job timeout). Prefill at ctx4096 stays unmeasured by
this run; noted as follow-up, not claimed.

No promotion, no default change (`--kv` default stays f32), no new
model download (pinned Qwen3-0.6B Q4_K_M only), no RunPod spend.

## Hypotheses

Written before first dispatch (rule 12).

- H0 identity [GH Actions t1, host CPU auto-stamped]: Paris verify
  clean for both arms; gen_sha present on every ctx4096 run. Prior
  s503 [VM t1, engine-v19] H5: repeated-pattern prompt at ctx>=512
  saturates to the EOS continuation `d58d6e2e9553`, identical
  across f32/f16; f16 short-ctx pin is `4a9dee8c4031`, f32
  `6f9867799d6f` (those pp128 pins are not expected at ctx4096).
  No fixed pin is registered for ctx4096 (new stratum); the two
  arms' gen_shas and their equality are the identity record.
  Note: at ctx4096 the sequence is 32x the pp128 pattern; the gen_sha
  is reported, not assumed (`gen_sha_from_gen_lines` hashes the
  gen id list).
- H1 admission: unconditionally admitted on the Actions runner —
  f32 RSS predicted ~1.4 GiB with default repack prefill (KV 224
  KiB/token x 4128 cap ~ 0.90 GiB + ~0.5 GiB base; orig-drop would
  be ~1.7 GiB, s503 correction) vs ~16 GiB runner RAM; no OOM
  expected. If a run dies or OOMs, record it honestly, no invented
  ratio.
- H2 paired decode f16/f32 at ctx4096 [GH Actions t1]: paired median
  ratio 0.90-1.25, expected direction positive (>=1.00). Why: KV
  bytes read per decode token halve at f16 (ctx4096 f32 940 MB /
  f16 470 MB per token, s506 arithmetic), while kv16 widening costs
  conversion ops; s231's single contended ctx4096 pair dec 1.149,
  pp 1.221; s296 ctx128 paired dec 0.954 (conversion cost dominates
  short ctx). Magnitude is what this row owes; direction is the
  hypothesis.
- H3 noise control [GH Actions t1]: f32-vs-f32 A/A paired median
  within 0.98-1.02 (harness aa_tolerance 0.02); outside ->
  inconclusive-aa, ratio reported but not claimed.
- H4 RSS: not captured by the harness this run (result schema keeps
  tok/s + gen_sha per round, not the raw stdout's `rss stage=end`);
  s503's ctx2048 measured delta (-229,436 KiB) and the 112 KiB/token
  formula (f32 224 KiB/token) remain the RSS record; this run does
  not add an RSS claim.

## Decision / kill line

Measurement row, no promotion gate: report paired f16/f32 decode
median + A/A + gen_shas labelled [GH Actions <host> t1]. If H3 A/A
clean and H0 identity clean, H2 direction is the answer; if A/A
fails, label inconclusive and no ratio claim. This record is the
stratum s716 (long-ctx f16 widen) and s598/s610 pricing cite.
No shipped default change either way.

## Method

Runner dispatch reuses `.github/workflows/bench-s648.yml` on
throwaway branch `hermes/s420-run` (never merged) with
`bench-s648/manifest.json` replaced by the committed
`s420-longctx-kvf16/manifest.json`; workflow file unchanged (the
hermes PAT cannot push `.github/workflows/` without workflow scope).
Harness runs `--rounds 2 --exit-on identity --var model=...`:

- baseline `f32`: shipped residue, `--ids {ids} --gen 32 --kv f32`.
- candidate `f16`: same binary, `--kv f16`.
- shape `ctx4096-tg`: pp 4096 (ids = 32x pp128 pattern), tg 32,
  metric tg, gate off (measurement; verdict `info`).
- A/A control auto-generated (f32 duplicated).
- taskset cpu0, t1; model/model sha256 pinned; compiler f7dca19;
  numbers labelled [GH Actions t1] + host stamped (s717), never
  compared to [VM t1].

Pins: engine source `engine-v20-residue/engine.rt` sha256
`b7cc1820c7cfedd3d1b2a214e6cbfbff2e0762cdd184ffbfa8111c859e8efef2`;
ids `s420-longctx-kvf16/ids_ctx4096.txt` (4096 ints, 32x
`engine-v20-residue/ids_pp128.txt`); model sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`;
compiler f7dca19eebf4b7552fce66cf3fc13e86b7353dfb; base main
`24205f5`.

## Hypotheses checked

Run 52857150213 — dispatched `bench-s648` at ref `hermes/s420-run`
(throwaway manifest override), completed 2026-12-30 23:18 UTC.
Host stamped: `[GH Actions EPYC-7763 t1]`; raw CPU `AMD EPYC 7763
64-Core Processor`, no host change mid-run. 2 rounds, interleaved
f32/f16/f32__aa, `taskset cpu0` t1, model sha256 verified, engine
source sha256 `b7cc1820...efef2` source_ok (pin class
unverifiable/no binary pin). Artifact copied to
`evidence-52857150213/` (bench-result, summary, per-run raw logs
with engine stdout incl. `rss stage=end` and `timing` lines).

| arm | median decode tok/s | rounds (decode tok/s) | prefill tok/s (raw logs) | peak hwm KiB |
|---|---:|---|---|---:|
| f32 | 9.88 | 10.15, 9.61 | 23.23, 21.53 | 1,387,992-1,387,996 |
| f16 | 7.775 | 7.64, 7.91 | 16.03, 15.97 | 929,188-929,236 |
| f32__aa | 9.895 | 10.17, 9.62 | 22.34, 20.96 | 1,387,992-1,387,996 |

Paired f16/f32 decode median **0.7879x** (per-round 0.7527, 0.8231);
A/A f32-vs-f32 median 1.0015x (per-round 1.00197, 1.00104; in band). Prefill derived from raw logs (not a
harness metric this run): f16/f32 0.690 and 0.742 (median ~0.716).
gen_sha `d58d6e2e9553` on every ctx4096 run of both arms (EOS
continuation of the repeated pattern, matches s503 H5's cross-kv
equality); short-prompt Paris verify clean both arms (verify gen_sha
`1b5d1aac0789`).

- H0 identity: **held.** Paris verify clean both arms; gen_sha
  present and equal across f32/f16 at ctx4096 (`d58d6e2e9553`).
- H1 admission: **held.** All 6 ctx4096 runs completed rc=0, no OOM
  (f32 peak 1.39 GB vs ~16 GiB runner); prefill ~176-195 s/run f32,
  ~256 s/run f16, decode 17 steps measured.
- H2 paired decode f16/f32: **FAILED.** Predicted 0.90-1.25 with
  positive direction (>=1.00); measured median **0.7879** [0.7527,
  0.8231] — shipped f16 is ~21% slower than f32 in decode at ctx4096
  on this host. Finding: with the shipped shift-trick `kv16_load`,
  f16 is **memory-only** (RSS -448 MiB) at ctx4096 on [GH Actions
  EPYC-7763 t1]; it does not speed decode. Direction agrees with
  s296/s332 short-ctx f16 penalty (0.954-0.960x) and s503's ctx2048
  noisy reading; contradicts s231's single contended ctx4096 pair
  (dec 1.149) — do not carry s231's direction forward. Implication
  for s716: its ctx4096 f16 decode >=1.05 gate is not met by the
  shipped widening (0.788x f32 here); reaching 1.05x f32 would need
  ~1.33x over shipped f16 from the cvtph/guardless form (s506
  fullcvt 1.81-1.94x attn f16 micro is attn-component only, not
  engine-level). Record, no gate change.
- H3 noise control: **held.** A/A f32-vs-f32 median 1.0015x inside
  0.98-1.02.
- H4 RSS: **measured from raw logs** (amendment: the harness result
  keeps only tok/s + gen_sha, but the per-run raw stdout is in the
  artifact, so peak hwm is recoverable): f32 1,387,992-1,387,996
  KiB; f16 929,188-929,236 KiB; delta **-458,756 / -458,804 KiB**
  (~-448 MiB), matching the s503 formula/ctx4096 prediction (~-459
  MB; s231 -458,740 KiB). So the memory half of the f16 story is
  confirmed at ctx4096; the speed half is not (H2).

Verdict: measurement row done, no promotion, no default change.
[GH Actions EPYC-7763 t1]: f16 halves ctx4096 KV RSS (-448 MiB) but
is slower than f32 on both decode (0.7879x paired) and prefill
(~0.716x raw) with shipped widening; auto's T=4096 f16 resolution
is a RAM policy, not a speed win on this host. Numbers are
[GH Actions EPYC-7763 t1] only, not compared to [VM t1]. This is
the stratum s716's gate cites; it must be re-read in that light.
