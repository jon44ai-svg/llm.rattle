#!/usr/bin/env python3
"""s343: static proved-crate CI audit gate (stdlib, no compiler).

Asserts ci.yml's proved job still stages/builds/runs exactly the
proved crates, stays dispatch/schedule-only, sha-verifies the
compiler, and keys Bazel cache on crates/**. q8k-quantize (f32 head, s445) must NOT appear as proved;
q8k-tail-proved (integer tail, s622) must. This catches
drift; it does not prove anything itself.
"""
import pathlib, re, sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
CI = (ROOT / ".github/workflows/ci.yml").read_text()
CRATES = ["q4k-asm", "q4k-block", "q6k-block", "matvec-proved", "matvec-q6-proved",
          "vnni-dot-proved", "vnni-bench", "q8k-tail-proved"]
fails = []
def need(cond, msg):
    if not cond: fails.append(msg)
for c in CRATES:
    need((ROOT / "crates" / c / "BUILD.bazel").exists(), f"{c}: no BUILD.bazel")
    need(c in CI, f"{c}: absent from ci.yml")
    need(f"//examples/{c}:" in CI, f"{c}: no bazel target in ci.yml")
    need(f"bazel-bin/examples" in CI and c.replace("-", "_") in CI,
         f"{c}: binary not run in ci.yml")
need("q8k-quantize" not in CI.split("proved:")[-1],
     "q8k-quantize skeleton leaked into proved job")
need("github.event_name == 'schedule'" in CI and "inputs.proved" in CI,
     "proved job trigger changed (must stay dispatch/schedule)")
# s743: compiler/library vendored sha-pinned release assets;
# sha256 verify lives in the fetch script both jobs call.
FETCH = (ROOT / "tools" / "fetch_openrattle.sh").read_text()
need("tools/fetch_openrattle.sh" in CI and " proved" in CI,
     "vendored fetch (proved mode) missing from ci.yml")
need("sha256sum -c" in FETCH, "compiler sha256 verify missing")
need("openrattleorg" not in CI, "upstream fetch reference in ci.yml")
need("hashFiles('crates/**')" in CI, "bazel cache key lost crates/**")
need(not re.search(r"uses:\s*\S+@(?!([0-9a-f]{40})\b)", CI),
     "unpinned action ref")
if fails:
    print("FAIL", *fails, sep="\n"); sys.exit(1)
print(f"proved-ci audit PASS: {len(CRATES)} crates staged+built+run, "
      "dispatch/schedule-only, q8k-quantize excluded")
