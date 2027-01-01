# s743 OpenRattle upstream wipe: vendored release assets

2027-01-01. Fresh final pod run 53057834595 failed in
`build_candidate` fetching `openrattleorg/rattle@01736db1`; upstream
repo is now empty (API 409 "Git Repository is empty", main 404).
Same breakage class: every workflow checkout/download-artifact from
`openrattleorg/rattle` (ci.yml unproved+proved, bench.yml,
bench-host-gen.yml at f7dca19; seven bench-*.yml at 01736db1) and
`qwen4-paris-s684/pod_paris.py` + `bench-runpod/pod_bench.py`
git-fetch of the stdlib tree. No pod retry/spend authorized; shipped
engine-v20-residue untouched; no promotion.

Parallel fix PR #465 (Jewel, merged main 025a62df) used codeload
tarballs from upstream; this PR supersedes that fetch route with
vendored release assets (no upstream dependency at all) and extends
it to bench workflows/proved/notebook. Jewel's RunPod balance
pre/post steps + RETRY-s743.md are kept.

Local survivors (only copies): `~/workspace/openrattle-01736db1`,
`~/workspace/openrattle-f7dca19`,
`~/workspace/tools/openrattle-ci-{01736db1,f7dca19}` compiler zips
(two downloads byte-identical each, recorded at pin time).

## Design (smallest robust)

Vendor as sha256-pinned assets on llm.rattle release
`openrattle-vendor-2027-01-01`, fetched by
`tools/fetch_openrattle.sh` (workflows) and directly by pod scripts:

- `rattle-f7dca19.zip` — compiler binary zip (47 MB; binary sha256
  is the existing CI pin 680a0512...). 01736db1 compiler zip already
  lives on release `rattle-compiler-qwen3-2026-12-27` (sha
  35d46ee2...), reused as-is.
- `openrattle-{01736db1,f7dca19}-library.tar.gz` — only
  `rattle/library/{core,os,access,heap,global,alloc,std,mapped}/src`
  (the crates every unproved/pod build passes to the compiler;
  5.8 MB raw, ~926-968 files) + LICENSE/NOTICE. Vendoring into the
  repo tree was rejected: 926+ files / 5.8 MB against a ~20 MB repo.
- `openrattle-f7dca19-proved.tar.gz` — Bazel workspace subset for
  ci.yml proved job: `openrattle/rattle/{root bazel files,antt,
  bazel,examples,library,logic,tests,third_party,tools,
  compiler/backend/refinement/model/source}` +
  `openrattle/antt/{Cargo.lock,Cargo.toml,LICENSE,crates,kernels,
  lib,port,third_party}` + `openrattle/x86-model/` (antt lib/port
  symlinks preserved). Excludes compiler
  sources (146 MB), docs/reference/bootstrap.

Tarballs are deterministic (sorted names, mtime/owner 0, gzip -n)
so sha256 pins are reproducible from the survivor trees; the
packaging script is `tools/package_openrattle_vendor.py`.

## Hypotheses

- H1: library-src tarball + pinned compiler zip suffices for every
  unproved build shape (ci.yml unproved list + engine-qwen4
  candidate): builds from an extracted tarball in a clean dir pass
  the same checks as from the survivor tree. Falsifier: compiler
  reads a file outside `library/*/src` (specs/proofs/tests).
- H2: proved-workspace tarball suffices for ci.yml proved job
  (bazel build of the 7 staged example targets + oracle checks)
  with no upstream checkout. Falsifier: bazel loads a package/file
  excluded above (compiler/, docs/, antt mathlib/fixtures...).
- H3: f7dca19 compiler zip binary sha256 == existing CI pin
  680a0512..., 01736db1 zip sha256 == pod pin 35d46ee2... (bytes
  already trusted; vendoring changes location, not identity).
- H4: after rewiring, no workflow/pod script references
  `openrattleorg` as a fetch source (grep gate in
  `tools/check_openrattle_vendor.py`, wired into ci.yml python job).

## Hypotheses checked

- H1 HELD (with a correction): first tarball preserved symlinks;
  `library/core/src/char.rt -> ../../third_party/rust/...` (219-223
  links per pin) broke the build (`can't read
  library/core/src/char.rt`). Packaging now dereferences symlinks
  in library tarballs. After that: engine-qwen4 candidate built
  from extracted 01736db1 tarball + pinned compiler in a clean dir
  [VM], `engine-qwen4/check.py` H1-H6 PASS; f7dca19 q4k_block built
  from tarball, oracle check ok [VM].
- H2 HELD after one correction: first proved dispatch
  (53059776559) FAILED (call_table repo rule needs `x86-model/`
  beside the workspace); added to tarball (sha 50a45e17...,
  33,707,377 B, asset replaced), re-dispatch 53060401682 proved
  job SUCCESS. Extract sanity local: 0 broken symlinks after
  adding `antt/third_party` (569 antt symlinks point into it).
- H3 HELD: f7dca19 zip binary sha256 == CI pin 680a0512...;
  01736db1 zip sha256 == pod pin 35d46ee2..., binary 42eebc14...
  Release asset digests reported by GitHub match all four pins.
- H4 HELD locally: `tools/check_openrattle_vendor.py` ok (wired
  into ci.yml python job); notebook clone also rewired (rule 11).

Assets (release `openrattle-vendor-2027-01-01`, id 505955806):
`rattle-f7dca19.zip` 47,372,122 B sha256 0c3edb1f...;
`openrattle-01736db1-library.tar.gz` 1,132,365 B 54371822...;
`openrattle-f7dca19-library.tar.gz` 1,152,162 B 414b0af6...;
`openrattle-f7dca19-proved.tar.gz` 33,707,377 B 50a45e17...
Local copies: `~/workspace/tools/openrattle-vendor-s743/`.
