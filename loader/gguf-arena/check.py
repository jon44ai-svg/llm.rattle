#!/usr/bin/env python3
"""Run gen + probe, diff canonical lines vs Python, assert probe ok=true."""
import subprocess
import sys

HERE = __file__.rsplit("/", 1)[0]
GGUF = "/tmp/gguf-arena-synthetic.gguf"
EXP = "/tmp/gguf-arena-expected.txt"

subprocess.run([sys.executable, HERE + "/gen_synthetic.py", GGUF, EXP], check=True)
out = subprocess.run([HERE + "/probe", GGUF], capture_output=True, text=True)
print(out.stdout, end="")
if out.returncode != 0:
    print(out.stderr, file=sys.stderr)
    raise SystemExit(f"probe exit {out.returncode}")

expected = open(EXP).read().splitlines()
got = out.stdout.splitlines()
missing = [line for line in expected if line not in got]
assert not missing, "missing/mismatched lines:\n" + "\n".join(missing)
bad = [line for line in got if " ok=false" in line]
assert not bad, "failed probes:\n" + "\n".join(bad)
probes = [line for line in got if line.startswith("probe ")]
print(f"ALL CHECKS PASS: {len(expected)} canonical lines exact, "
      f"{len(probes)} probe lines, 0 ok=false")
