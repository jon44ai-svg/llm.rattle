#!/usr/bin/env python3
"""s278: CI forced-rung dispatch gate.

Builds archive/perf-dispatch-integrate/test_dispatch (baseline x86-64, runtime
dispatch) and runs it once. The binary itself forces every rung the
host supports via RATTLE_DISPATCH=scalar|avx2|avx-vnni-256|
avx512-vnni-512 (both regimes, source=override, 0 overhead), plus
static and auto x5, ladder/pick unit tests, and exactness vs the
scalar oracle. Unsupported rungs SKIP exactness and are not forced,
so this is safe on any x86-64 runner; scalar is the oracle.
External RATTLE_DISPATCH is intentionally overwritten by the test.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "archive" / "perf-dispatch-integrate"


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        exe = Path(td) / "test_dispatch"
        subprocess.run(
            ["gcc", "-O3", "-march=x86-64", "-Wall", "-Wextra",
             "-o", str(exe), str(SRC / "test_dispatch.c"),
             str(SRC / "dispatch.c")],
            check=True)
        out = subprocess.run([str(exe)], capture_output=True, text=True,
                             timeout=300)
    print(out.stdout, end="")
    if out.stderr:
        print(out.stderr, file=sys.stderr, end="")
    fails = []
    if out.returncode != 0 or "RESULT PASS" not in out.stdout:
        fails.append("test_dispatch did not RESULT PASS")
    for marker in ("ladder tests done", "pick tests done",
                   "override tests done"):
        if marker not in out.stdout:
            fails.append(f"missing: {marker}")
    exact = dict(re.findall(r"exactness (\S+)\s+(OK|SKIP[^\n]*|MISMATCH)",
                             out.stdout))
    if len(exact) != 3:
        fails.append(f"expected 3 exactness rungs, got {exact}")
    bad = {k: v for k, v in exact.items() if v == "MISMATCH"}
    if bad:
        fails.append(f"exactness failures: {bad}")
    autos = re.findall(r"init auto \d+: decode=(\S+) prefill=(\S+) "
                       r"source=(\S+).*checksum=(\S+)", out.stdout)
    if len(autos) != 5 or any(a[3] != "OK" for a in autos):
        fails.append(f"auto inits not 5x checksum OK: {autos}")
    forced = [k for k, v in exact.items() if v == "OK"]
    print(f"check_dispatch: exact rungs={forced} auto picks="
          f"{[(a[0], a[1], a[2]) for a in autos]}")
    if fails:
        print("check_dispatch FAIL:", "; ".join(fails))
        return 1
    print("check_dispatch PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
