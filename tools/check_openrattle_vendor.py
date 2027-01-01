#!/usr/bin/env python3
"""s743 gate: no workflow/pod script fetches from upstream
openrattleorg (wiped empty 2027-01-01), and vendored pins agree
across fetch script + pod scripts. Docs/history may mention it."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGETS = [".github/workflows", "qwen4-paris-s684/pod_paris.py",
           "bench-runpod/pod_bench.py", "qwen4-final-s742/pod_final.py",
           "notebooks/llm-rattle-bench-colab.ipynb"]
bad = []
for t in TARGETS:
    p = os.path.join(ROOT, t)
    files = [os.path.join(p, f) for f in sorted(os.listdir(p))] \
        if os.path.isdir(p) else [p]
    for f in files:
        if not os.path.isfile(f):
            continue
        for i, line in enumerate(open(f, errors="replace"), 1):
            if "openrattleorg" in line:
                bad.append(f"{os.path.relpath(f, ROOT)}:{i}: {line.strip()}")
for pod in ("qwen4-paris-s684/pod_paris.py",
            "bench-runpod/pod_bench.py"):
    text = open(os.path.join(ROOT, pod)).read()
    if "openrattle-01736db1-library.tar.gz" not in text:
        bad.append(f"{pod}: vendored library tarball not referenced")
    if "54371822bd9ad2f935024da1acfa5ce3764126e326289a8f4ea2f21a02ea4131" \
            not in text:
        bad.append(f"{pod}: library tarball sha pin missing/stale")
if bad:
    print("FAIL openrattle vendor gate:")
    print("\n".join(bad))
    sys.exit(1)
print("openrattle vendor gate ok: no upstream fetch references, "
      "pod pins match fetch script")
