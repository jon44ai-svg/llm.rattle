# bench/harness — llm.rattle benchmark harness (s690, Phase 1; vendored 1.0.0 s731)

One runner for every bench experiment, replacing bespoke per-experiment
`run.py` copies (46 at inventory time, see `docs/BENCH-INVENTORY.md`).
Stdlib-only Python. Since Phase 4 (s731) `harness.py` is a byte-identical
vendored copy of **bench-harness 1.0.0** from `jon44ai-svg/agent-tools`
(`scripts/bench_harness.py`, PR #7) — generic core upstream, rattle
manifests/evidence here. Sync point + update procedure: `VERSION` +
`SYNC.md` in this directory; do not edit `harness.py` in place.
`bench_interleaved.py` upstream is now a deprecated shim over the same
core; the `rattle-engine` adapter name remains as an alias for `tokps`.

## Hypotheses

- H1: One harness subsumes the bespoke runners' core (census ≥87% feature
  overlap) without importing engine internals — targets are external commands.
- H2: Synthetic paired-ratio verdict is exact (110 vs 100 → 1.1000x, A/A 1.0).
- H3: Phase 1 takes 120–180 min (plan estimate, pre-registered).

## Usage

    python3 bench/harness/harness.py path/to/manifest.json --out result.json
    python3 bench/harness/harness.py path/to/manifest.json --markdown
    python3 bench/harness/harness.py path/to/manifest.json --check   # validate only

Phase 3 (s713) CI flags: `--var K=V` (repeatable; `K=@[json,list]`
splices a list var into a command), `--rounds N`, `--raw-dir DIR`
(per-run raw output), `--summary-md/--summary-txt/--notices PATH`,
`--exit-on identity` (exit 0 unless identity fails; verdicts still
reported — preserves workflows whose only hard gate was identity).
Vars also substitute into `machine`/`hypotheses` strings.

Exit 0 = every candidate verdict `pass` (or identity ok with
`--exit-on identity`); 1 = run failure or non-pass verdict;
2 = manifest/rule error. See `examples/manifest.example.json`.
CI consumers: `bench-actions/manifest.json` (bench.yml),
`bench-s648/manifest.json` (bench-s648.yml),
`bench-runpod/manifest.json` (runpod-bench.yml t1 section, via
pod_bench). See `phase3-ci-rewire.md`.

## Manifest (`bench-manifest/1`)

- `machine`: bracketed machine+thread label, e.g. `"[VM t1]"` — required.
  Place+threads only; the harness stamps the detected host CPU slug
  into the result label (`[VM EPYC-9D64 t1]`, s717).
- `expect_host`: optional host slug (e.g. `"EPYC-9D64"`); mismatch with
  the detected host refuses to run (baseline on the wrong host).
- `hypotheses`: file containing `## Hypotheses` — required, checked first.
- `rounds` / `warmup` / `timeout_s`.
- `shapes`: grid of `{name, pp, tg, depth, threads}`; command placeholders
  `{pp} {tg} {depth} {threads} {shape}`.
- `targets`: `{name, adapter, command, parse_regex?, pins, identity}`.
  Adapters: `generic` (command+regex), `rattle-engine` (tok/s + gen_sha),
  `ggml` (llama-bench table). Pins record engine SHA, model
  repo/revision/sha256, ggml build, compiler pin — whatever reproduces it.
- `identity`: per target `{expect_gen_sha, require_gen_sha, output_contains}`;
  manifest-level `identity.require_equal_gen_sha` for cross-target equality.
- `promotion`: `{min_median_ratio, aa_tolerance}` — verdict only, never
  auto-promotion (Jon's call). Per-shape `min_median_ratio` overrides;
  target `gate: false` yields verdict `info` (reference arms).
- `parity_bands` (s722): `[{numerator, denominator, metric|shape,
  centre, tolerance, host, provenance}]` — registered paired-ratio
  band for a target pair, host-scoped: on another host the verdict is
  `not-applicable-host`, never applied cross-host. Gated by identity
  and A/A (`identity-fail` / `inconclusive-aa` beat parity-pass).
  Fair6 A/B pp 1.079±0.03, tg 0.9958±0.03, both EPYC-9D64 only
  (`fair6-ab-band.md`).
- Pins (s722): full-binary sha256 is build-path-dependent (embedded
  source path, s721), so rattle arms pin `source_file` +
  `source_sha256` + `source_build_path` (canonical) +
  `bin_sha256_canonical` + `text_sha256` (.text = code identity),
  with target `binary` naming the built file. Harness classifies
  each arm before running: `exact | path-only | code-mismatch |
  source-mismatch | missing-binary | unverifiable`; code/source
  mismatch blocks verdicts, path-only does not. `--check` prints
  bands + pin classes and fails on code/source mismatch.
- Phase 2 (s691) extensions, forced by s648/fair6 migration: shape
  `metric` + target `parse_regex_by_metric` (pp/tg metric shapes),
  shape `ids_file` + `{ids}` placeholder, manifest `vars` placeholders
  (e.g. `{model}`), `identity.gen_sha_from_gen_lines` (engines don't
  print gen_sha; computed as the bespoke runners did),
  `identity.expect_gen_sha_shapes`, target `verify_command` (Paris
  gate, run once), rotated round order. Reference manifests:
  `bench-fair6/manifest.json`, `bench-s648/manifest.json`; parity
  record `bench/harness/phase2-parity.md`.

## Result (`bench-result/1`)

Embeds the full manifest, environment (host slug + raw CPU/OS/Python/
timestamp), per-shape raw per-round values, paired ratios vs baseline,
A/A control ratio, identity verdicts, and per-candidate verdict:
`pass | below-gate | identity-fail | inconclusive-aa |
inconclusive-host-change`. Top-level `machine` is the host-stamped
label, `machine_base` the manifest label, `host` the slug — additive
fields, `bench-result/1` stays backward readable (no schema bump).
Per-shape `parity` verdicts and top-level `pin_verification` are
additive fields. Identity is checked before any speed verdict.
`compare_results`
refuses cross-machine pairs, cross-host pairs
(`inconclusive-host-change`), and legacy results with no recorded
host (`unknown-host`, never silently equal); host is recovered from
`environment.host`, else `environment.cpu`, else the label token.
Host changing mid-run downgrades verdicts to
`inconclusive-host-change`. A result file alone must reproduce the run.
Why (s695/s717): the VM host migrated EPYC 9D64→7D13 under one
`[VM t1]` label and pp parity failed in a quiet window; place labels
alone hide host changes. See `fair6-rebaseline.md`.

## Methodology (non-negotiable)

Interleaved round-robin, warmup discarded, paired ratios headline,
machine+host+thread label on every number, hypotheses pre-registered,
identity before speed, no cross-machine or cross-host ratios.

## Hypotheses checked

- H1 held: adapters are external commands; census features covered
  (inventory §"must subsume" 1–11; RSS capture deferred — optional per
  target, not in Phase 1 scope).
- H2 held: 10/10 unit tests, synthetic ratio exactly 1.1, A/A exactly 1.0,
  identity-fail blocks verdict while keeping the ratio.
- H3 failed (favourably): ~35 min actual vs 120–180 estimate — converging
  with bench_interleaved semantics removed most design risk. Update:
  harness-shaped work with a reference implementation ≈ 1/4 estimate.
