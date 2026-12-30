# s721 — fair6 B-build pp gap investigation

Jon approved 2026-12-30 21:19 IST. s717 re-baseline
(`fair6-rebaseline.md`): two quiet sessions [VM EPYC-9D64 t1],
A/C in bands, identity held, but A/B pp 1.0786/1.0789 vs
pre-registered band 0.9952±0.03 both sessions — systematic.
B binary sha `831d8f56…` vs fair6 pin `394f46fc…` (archive
move broke B's transform paths; s717 built B from a /tmp
copy). A sha = pin exactly. Question: (a) build-provenance
artifact, (b) real A-vs-B engine difference the original
fair6 masked, or (c) harness/manifest asymmetry?

Arms (bench-fair6/README.md, s455): A = `engine-v19-kvauto`,
B = `engine-v19` (pre-kvauto: v17 + i16fix/fusedrope/
argmax/simdquant), C = ggml b13368. Original fair6
(2026-12-28, main `7882706`, loaded session H6 failed):
A pp 65.75 / B pp 65.84 tok/s, A/B pp paired 0.9952 [VM t1].

## Provenance findings (before any bench)

- B source is not the difference: re-running B's transform
  chain (v17 + 4 archive stage transforms, paths repaired in
  a scratch layout) regenerates `engine.rt` byte-identical
  to committed `archive/engine-v19/engine.rt`
  (sha256 `d0aedac0…`, 6684 lines, diff 0 lines).
- Binary sha is path-determined, code is not: the rattle
  build embeds the absolute source path (panic-location
  strings). A built from canonical
  `~/workspace/llm.rattle/engine-v19-kvauto/engine.rt`
  reproduces pin `c2a52b29…` exactly; same source from a
  worktree path gives `dc27e125…` with `.text`
  byte-identical (741360 B, sha256 `50c58d2c…`) and
  same-size `.rodata` differing only in path strings.
  B likewise: worktree-path build `cc8c3dde…`, /tmp-copy
  build `697c1b5b…`, `.text` byte-identical both
  (631200 B, `a4252d42…`). Original B was built pre-archive
  from `~/workspace/llm.rattle/engine-v19/engine.rt`
  (archive move s667 landed after fair6); s717's /tmp copy
  path explains its sha mismatch with zero code change.
- Manifest asymmetry: none found. A/B commands identical
  shape (`--ids`, `--gen 128`, `--prefill orig-drop`,
  `--chunk 64`, taskset -c 3), same model pin, same
  identity gate. Harness rotates order, interleaves.
- Broken paths in tree (class): `archive/engine-v19/
  transform.py` sets `ROOT = HERE/..` (= `archive/`), so
  V17 resolves to nonexistent `archive/engine-v17/` and
  stages to `archive/archive/engine-v18-*`; `build.sh`
  references `$HERE/../engine-v17`. Same pattern in 12
  sibling archive transforms (evidence dirs, not touched).
  Fix here: engine-v19 transform/build paths resolve from
  repo root so B builds from tree; regression test asserts
  every referenced path exists.

## Hypotheses

Written before the bench run. Host at claim: Intel Xeon
Platinum 8321HC (VM migrated again; slug `Xeon-8321HC`) —
not EPYC-9D64, so absolutes and A/C do not compare to the
s717 baseline; the A/B within-session ratio is the
question. Manifest `bench-fair6/manifest-bgap-s721.json`,
baseline A_canon (pin sha), arms B_v19 + A_pathctl
(A from worktree path, path-only control), pp128/gen128,
9 rounds (tg variance, s717 H4), warmup 0, taskset -c 3.
Quiet gate: loadavg1 < 1.5 AND cpu3 busy < 15% sampled,
bounded wait ~20 min; load + cpu3 recorded before/after.

- H1 (path cosmetic): A_pathctl/A_canon paired pp median
  within 0.98–1.02 [VM Xeon-8321HC t1]. Why: `.text`
  byte-identical, only rodata path strings differ.
- H2 (gap real): A_canon/B_v19 paired pp median 1.04–1.12
  [VM Xeon-8321HC t1], i.e. s717's ~1.079 reproduces on a
  different host with pin-sha A. Why: provenance and
  asymmetry excluded above; original fair6 session was
  loaded (H6 failed, loadavg 2.30 start) and its A/B pp
  0.9952 is the outlier vs two quiet s717 sessions agreeing
  to 0.03%. If instead A/B pp lands 0.97–1.03, gap was
  provenance/host and H2 fails.
- H3 (tg): A_canon/B_v19 paired tg median 0.99–1.05
  [VM Xeon-8321HC t1] (s717 A/B tg 1.0200/1.0145 held band;
  pp-specific gap, decode near parity).
- H4 (identity/A/A): gen_sha `6f9867799d6f` + Paris clean
  all arms; A/A pp and tg medians within 0.98–1.02 at
  9 rounds [VM Xeon-8321HC t1], else session inconclusive.
- Estimate: provenance ~15 min (done), fix+test+doc
  ~15 min, bench wall ~10 min quiet, PR/CI ~15 min.

Numbers are harness-parity evidence only, not a speed
claim, and do not transfer to Jon's PC or phone.

## Session 1 result + session 2 hypotheses

Session 1 2026-12-30 19:24–19:49 UTC [VM Xeon-8321HC t1],
quiet gate met at start (loadavg1 0.62, cpu3 3.5% busy;
after loadavg1 1.99, cpu3 8.5%). Identity held all arms.
pp medians tok/s: A_canon 25.24, B_v19 24.05 (paired
B/A 0.9529), A_pathctl 24.30 (paired 0.9651), A/A 0.9704
— A/A outside 0.98–1.02, so per H4 the pp session is
inconclusive on its own: raw pp values span 21.4–26.9
tok/s (±10% steal noise on this host), and every arm
paired below baseline including A/A itself. tg: A_canon
10.75, B_v19 11.02 (paired B/A 1.0186), A_pathctl paired
1.0037, A/A 1.0134 held [VM Xeon-8321HC t1].
Evidence: `bench-fair6/harness-result-bgap-s721.json`.

Session 2 (written before running): same arms/rounds/host
gate, baseline swapped to B_v19
(`bench-fair6/manifest-bgap-s721-b.json`) so rotation slots
and the A/A control move to B. Predictions
[VM Xeon-8321HC t1]:
- H5: if the pp gap is real, A_canon/B_v19 paired pp
  median > 1.02 and A_pathctl/B_v19 within ±0.02 of
  A_canon/B_v19 (path cosmetic), B/B A/A within
  0.98–1.02. If session 1 was slot/drift bias, A/B pp
  median lands 0.98–1.02 or B/B shows the same ~0.97 bias.
- H6: tg B/A paired median again 1.00–1.04 (B decode
  at/above A on this host), identity held.

## Hypotheses checked

Session 2 2026-12-30 19:49–20:14 UTC [VM Xeon-8321HC t1],
quiet gate met (loadavg1 1.37→1.24, cpu3 4.5%→7.5% busy),
baseline B_v19. Identity held all arms. pp medians tok/s:
B_v19 25.45, A_canon 25.82 (paired A/B 1.0016),
A_pathctl 26.67 (paired 1.0479), B/B A/A 1.0031 held.
tg medians: B_v19 11.07, A_canon 11.20 (paired 1.0487),
A_pathctl paired 1.0145, B/B A/A 1.0393 outside band.
Evidence: `bench-fair6/harness-result-bgap-s721-b.json`.

- H1 path cosmetic: **inconclusive on this host.**
  A_pathctl paired pp 0.9651 (s1, vs A/A 0.9704) and
  1.0479 vs A_canon 1.0016 (s2) [VM Xeon-8321HC t1] —
  same `.text`, ±4–5% paired-median swings. Path effect
  is indistinguishable from this host's steal noise; the
  `.text`-identity evidence stands regardless.
- H2 gap real: **not reproduced on Xeon-8321HC, not
  refuted for EPYC-9D64.** A/B pp paired 1.0494 (s1,
  A/A-biased) and 1.0016 (s2, A/A clean)
  [VM Xeon-8321HC t1] vs s717 1.0786/1.0789 twice
  [VM EPYC-9D64 t1] agreeing to 0.03%. This host's
  paired-median noise (±4–5% at 9 rounds, raw ±10%)
  cannot resolve the question; the two quiet EPYC
  sessions remain the strongest evidence.
- H3 tg: **failed as stated.** A/B tg paired 0.9817 (s1)
  and 1.0487 (s2) [VM Xeon-8321HC t1], A/A tg failed s2
  (1.0393) — tg ratio on this host is noise-dominated.
- H4 identity/A/A: identity **held** both sessions
  (gen_sha `6f9867799d6f`, Paris clean); A/A pp failed s1
  (0.9704), held s2 (1.0031); A/A tg held s1, failed s2.
  Per pre-registration both sessions are inconclusive as
  standalone parity evidence on this host.
- H5/H6 (session 2): H5 **failed** (A/B pp 1.0016, in
  the slot-bias range, though B/B A/A held 1.0031);
  H6 **failed** (tg B/A 0.9536 s2 vs 1.0186 s1).

## Verdict

Root cause of the s717 A/B pp band failure is **not**
build provenance and **not** harness asymmetry:
B source regenerates byte-identical, B `.text` is
byte-identical across build paths, A reproduces its pin
sha from the canonical path, and A/B manifest commands
are symmetric. The B sha mismatch (`831d8f56…` vs pin
`394f46fc…`) is fully explained by the absolute source
path embedded in the binary — original B built pre-archive
from `~/workspace/llm.rattle/engine-v19/`, s717 B from a
/tmp copy. Code compared in s717 was the pinned code.

So on EPYC-9D64 the ~8% A-over-B pp gap is a real
engine difference (A-stack transforms vs v19) that the
original loaded fair6 session masked (H6 failed there;
A/B pp 0.9952 is retired as parity evidence). On
Xeon-8321HC the gap did not reproduce (1.0016 paired,
A/A clean) but that host's noise floor (±4–5% paired
median) is too high to call the gap host-specific vs
absent; resolving that needs a quiet EPYC-9D64 session
or many more rounds — Jon's call, not run here.

Baseline handling (recommendation, no thresholds tuned):
keep the s717 re-baseline; re-register the A/B pp parity
band around 1.079 for [VM EPYC-9D64 t1] or retire A/B
parity in favour of A/C (Jon's call). Manifest `bin_sha256`
pins are build-path-dependent: record source sha + build
path alongside, or pin `.text` hash instead. Fixed here:
`archive/engine-v19` transform/build paths resolve in-tree
again (regression test `bench/harness/test_fair6_paths.py`,
21/21 harness tests); 12 sibling archive transforms share
the broken pattern and were left as evidence.

Estimate vs actual: ~55 min predicted; ~54 min wall
claim→session-2 end, of which bench 50 min (two 25-min
sessions on the slow host vs 10 predicted for one).
