#!/usr/bin/env python3
"""s285: compare proved vnni_dot vs C twins bench output.

Reads lines: vnni <variant> shape=<s> elements=<n> best_ns=<ns>
checksum=<c>. Fails unless every shape has proved/c1/c4 with equal
checksums. Prints Gelem/s table + ratios (proved/c1, c4/c1).
"""
import sys

rows = {}
for line in sys.stdin:
    p = line.split()
    if len(p) < 6 or p[0] != "vnni":
        continue
    kv = dict(x.split("=", 1) for x in p[2:] if "=" in x)
    rows.setdefault(kv["shape"], {})[p[1]] = (
        int(kv["elements"]), int(kv["best_ns"]), int(kv["checksum"]))

order = ["row256", "row1024", "row3072", "cache", "stream"]
print("| shape | proved Gelem/s | c1 | c4 | proved/c1 | c4/c1 | checksum |")
print("|---|---:|---:|---:|---:|---:|---:|")
for shape in order:
    r = rows.get(shape, {})
    if set(r) != {"proved", "c1", "c4"}:
        print(f"FAIL {shape}: variants {sorted(r)}")
        sys.exit(1)
    checks = {v[2] for v in r.values()}
    if len(checks) != 1:
        print(f"FAIL {shape}: checksum mismatch {r}")
        sys.exit(1)
    g = {k: v[0] / v[1] for k, v in r.items()}  # elem/ns = Gelem/s
    print(f"| {shape} | {g['proved']:.2f} | {g['c1']:.2f} | {g['c4']:.2f} "
          f"| {g['proved']/g['c1']:.3f} | {g['c4']/g['c1']:.3f} "
          f"| {checks.pop()} |")
print("checksums identical across proved/c1/c4 for all shapes")
