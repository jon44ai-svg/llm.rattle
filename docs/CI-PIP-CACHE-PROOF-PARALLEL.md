# CI pip cache (s386) + parallel proof job design (s387)

2026-12-27, follow-up to CI-SPEED-AUDIT (s377) levers 2–3.
s386 is implemented in `.github/workflows/ci.yml`; s387 is
design only — not implemented, gated on [GH Actions] timings.

## Hypotheses

Written before the change (rule 12); no local bench can price
a runner-side download cache, so speed claims wait for
[GH Actions] step times.

- H1: pip cache is a pure download saving with zero gate
  change: same pins, same install commands modulo `-r`,
  cache key = requirements-file hash (setup-python built-in).
  Expected [GH Actions]: pip step drops to cache-restore +
  local wheel install on hit; magnitude unclaimed until read.
- H2: splitting the numpy proof suites into a parallel job
  only pays if the python job is on the PR critical path.
  Local share [VM t1] (s377): q8quant 51.66s + f32 43.37s +
  softmax-full 8.87s = 103.9s of 137.9s timed. Duplicate
  checkout+setup+pip on the new job eats part of that;
  net win is runner-dependent, hence design-then-measure.

## s386: what changed

- New pin files, single source per job:
  `.github/requirements-python.txt` (`numpy==1.26.4`,
  `gguf==0.19.0`) and `.github/requirements-unproved.txt`
  (`numpy==1.26.4`) — byte-identical pins to the previous
  inline installs.
- Both `setup-python` steps (already SHA-pinned) gain
  `cache: pip` + `cache-dependency-path:` pointing at their
  pin file; install steps become `pip install -r <file>`.
  No new action, no secret, no version drift: a pin bump
  changes the file hash, so the cache key rolls automatically.
- Failure mode is benign: cache miss/eviction = today's
  behaviour (download). A stale wheel cannot be installed
  because pip still resolves the exact `==` pins.
- Not claimed: any seconds saved. Verify on the next PR
  runs [GH Actions]: first run populates, second should hit;
  compare the pip step duration before/after. If the saving
  is <5s, keep anyway (zero maintenance) but stop citing it.

## s387: parallel proof job — design, gated

Trigger to implement (measure first, s377 lever 1): median
python-job duration over ~20 PR runs [GH Actions] exceeds
the unproved job's, or exceeds 80% of it with the proof step
>60s [GH Actions]. Until then this stays a design; splitting
on faith could add a fourth chain that sets wall-clock.

If triggered, exact shape:

- New job `proof-suites` (name: "proof suites (tested, not
  proved)"), `ubuntu-24.04`, `timeout-minutes: 10`, no
  `needs:` — runs parallel to python + unproved.
- Steps: checkout (same SHA pin, persist-credentials false),
  setup-python 3.12 with the s386 pip cache
  (`.github/requirements-python.txt`), install `-r` that
  file, then the three suites verbatim:
  `proof-q8quant/test_q8quant_props.py`,
  `proof-f32/test_f32_lemmas.py`,
  `proof-softmax/test_softmax_props.py` (`-I` as today).
- Remove exactly that one step from the python job; the
  stdlib harnesses (repack/softmax/rmsnorm) stay in python —
  they are cheap and needle-check engine sources.
- Coverage is identical: same commands, same pins, same
  failure semantics (any suite red = PR red). Nothing is
  shrunk, sampled, or made advisory — tested-not-proved
  coverage is the point (s353/s363).
- Costs accepted: duplicate checkout/setup/pip-restore
  (~seconds), one more required-check name if branch
  protection enumerates checks (Jon/settings call), and
  gguf wheel downloaded needlessly (shared pin file; split
  only if measured to matter).
- Rejected alternatives: backgrounding suites inside the
  python job (`&` + `wait`) — interleaved logs, CPU
  contention between suites, muddy failure attribution;
  matrix sharding per suite — three setups to save the
  smallest suite's 8.87s [VM t1]; path filters (s377 H4).

## Hypotheses checked

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | zero gate change, download saving on hit | static: pins byte-identical, YAML parses, check_links/proved-ci green locally [VM t1]; no [GH Actions] run yet (no push in this row) | held statically; speed inconclusive until PR runs read |
| H2 | split pays only if python is critical-path | no [GH Actions] job timings pulled in this row | inconclusive by design — trigger above decides |
