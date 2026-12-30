# s722 — fair6 A/B pp band re-registered at 1.079 [VM EPYC-9D64 t1]

Jon chose 2026-12-31 00:26 IST: re-register the A/B pp parity
band around 1.079, over retiring A/B parity in favour of A/C.
Provenance: s717 re-baseline (`fair6-rebaseline.md`) measured
A/B pp paired medians 1.0786 / 1.0789 in two quiet sessions
[VM EPYC-9D64 t1]; s721 (`fair6-b-pp-gap.md`) proved the gap
real — B source regenerates byte-identical, B `.text`
byte-identical across build paths, the sha mismatch was the
embedded absolute source path only. Original fair6 A/B pp
0.9952 (loaded session, H6 failed there) stays retired as
parity evidence.

## Registered bands (bench-fair6/manifest.json `parity_bands`)

| pair | metric | centre | tolerance | host scope |
|---|---|---:|---:|---|
| A_kvauto/B_v19 | pp | 1.079 | ±0.03 | EPYC-9D64 only |
| A_kvauto/B_v19 | tg | 0.9958 | ±0.03 | EPYC-9D64 only |

- pp centre 1.079 = mean of s717 sessions (1.0786, 1.0789;
  spread 0.0003, 0.03%) [VM EPYC-9D64 t1]. Width ±0.03 is
  the prior band width, unchanged — not widened to make
  future runs pass, and not narrowed either: two sessions on
  one day do not bound day-to-day drift, and A/A pp in those
  sessions was 1.0027 / 1.0000, so ±0.03 is ~15–30x the
  observed A/A deviation while still catching a return to
  the retired 0.9952 (which would fail by 0.054).
- tg band kept at the original centre 0.9958 ±0.03, NOT
  re-centred: s717 A/B tg 1.0200 / 1.0145 [VM EPYC-9D64 t1]
  held the band, but A/A tg failed both sessions
  (0.9719 / 1.0413 vs 0.98–1.02), so those sessions are not
  clean tg evidence to re-centre on. Re-centring tg waits
  for a session with A/A tg in band. The A/A tg caveat
  stands: more rounds, not a wider band — manifest rounds
  raised 5 → 9 (s721 used 9; paired medians stay comparable
  to the 5-round s717 sessions, with tighter spread).
- Host-scoped: both bands apply only on EPYC-9D64. The
  manifest already pins `expect_host: EPYC-9D64` (harness
  refuses to run elsewhere), and band evaluation itself
  reports `not-applicable-host` on any other host — other
  hosts need their own baseline (s721: Xeon-8321HC noise
  floor ±4–5% paired median can neither reproduce nor
  refute the 1.079 gap). No cross-host band application.
- A/C bands unchanged and not machine-registered here:
  pp 0.5382 ±0.05, tg 0.7734 ±0.05 [VM EPYC-9D64 t1]
  (s717 held both: pp 0.5270/0.5552, tg 0.7482/0.7870).

## Pin scheme (s721 recommendation, implemented)

Full-binary `bin_sha256` is build-path-dependent (absolute
source path embedded in `.rodata`), so A/B pins now record,
per arm: `source_file` + `source_sha256` (the `.rt` in
tree), `source_build_path` (canonical path whose build
reproduces the recorded full-binary sha),
`bin_sha256_canonical` (that sha, kept as provenance, not
the gate), and `text_sha256` (`.text` section hash — the
code identity). Harness verifies before running and
classifies each arm: `exact` (full sha matches),
`path-only` (full sha differs, `.text` matches — cosmetic
path strings, s721), `code-mismatch` (`.text` differs),
`source-mismatch` (in-tree source differs from pin),
`missing-binary`, `unverifiable`. Code/source mismatch
blocks speed verdicts like an identity failure; path-only
does not. Result carries `pin_verification` per target
(additive, `bench-result/1` unchanged). C_ggml keeps its
prebuilt pin (`ggml_build` b13368 + model sha256); its
wrapper binary `.text` is not a meaningful code pin.
Verified 2026-12-31 by rebuilding A/B from this worktree
(compiler openrattle-01736db1, as fair6): A `.text`
741360 B sha256 `50c58d2c0245…`, B `.text` 631200 B
`a4252d422ee6…` — exact match to s721's recorded prefixes
and sizes, full hashes now in the manifest. Source hashes:
A `engine-v19-kvauto/engine.rt` `544fb7df…`,
B `archive/engine-v19/engine.rt` `d0aedac0…` (s721).

## Hypotheses

Written before implementation; verification is synthetic +
`--check`, no bench run (Jon's fence: none required).

- H1: manifest loads under `--check`; parity bands and pin
  verification report without running targets.
- H2: synthetic A/B at ratio 1.079 [VM EPYC-9D64 t1] →
  `parity-pass`; at 0.9952 → `parity-fail`; on another host
  → `not-applicable-host`; A/A out of tolerance →
  `inconclusive-aa`, never a pass.
- H3: pin classes exact on synthetic ELF fixtures: identical
  file `exact`, same `.text` different other bytes
  `path-only`, different `.text` `code-mismatch`, changed
  source `source-mismatch`; code/source mismatch blocks the
  speed verdict, path-only does not.
- H4: worktree-built A/B binaries (path differs from
  canonical) verify `path-only` against the new manifest
  pins — the s721 situation, now classified instead of
  recorded as a bare sha mismatch.
- H5: existing harness tests still pass unchanged
  (bench-result/1 backward readable; additive fields only).
- Estimate: implementation+tests+docs ~30–45 min, PR/CI
  ~15 min. No bench wall time.

## Hypotheses checked

- H1 held: `--check` on `bench-fair6/manifest.json` prints both
  bands (pp 1.0790±0.0300, tg 0.9958±0.0300, host=EPYC-9D64) and
  pin classes (`missing-binary` for both rattle arms until built
  to /tmp/bench6*), exit 0, nothing run.
- H2 held: synthetic tests — 1.079 → `parity-pass`, 0.9952 →
  `parity-fail`, EPYC-7D13 → `not-applicable-host`, A/A out of
  tolerance → `inconclusive-aa`.
- H3 held: synthetic ELF fixtures classify exact / path-only /
  code-mismatch / source-mismatch / missing-binary /
  unverifiable; code-mismatch blocks verdict (`identity-fail`),
  path-only passes. One bug caught by H4 verification, not by
  fixtures: ELF64 `e_shoff` offset (0x28, fixture had mirrored
  the wrong 0x20) — fixed in parser and fixture.
- H4 held: worktree-built A/B verified `path-only` against the
  new manifest pins via `--check` (binary paths pointed at the
  verification builds), exit 0. `.text` hashes match s721
  prefixes/sizes exactly (A 741360 B `50c58d2c…`, B 631200 B
  `a4252d42…`).
- H5 held: 24/24 harness tests (19 prior + 5 s722) +
  2/2 fair6-paths tests. Result fields additive
  (`parity`, `pin_verification`); `bench-result/1` unchanged.
- No bench run: bands are registered from s717 evidence, not
  re-measured here. Next fair6 run on EPYC-9D64 (9 rounds)
  is the first live parity check against 1.079±0.03 pp /
  0.9958±0.03 tg [VM EPYC-9D64 t1].
