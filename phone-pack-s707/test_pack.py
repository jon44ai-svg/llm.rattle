#!/usr/bin/env python3
"""s707 pack gate [VM]: verify/stage idempotence/noexec/plan honesty."""
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.join(HERE, "pack.py")


def run(*args):
    return subprocess.run([sys.executable, PACK, *args],
                          capture_output=True, text=True)


def tree_hashes(root):
    out = {}
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            out[os.path.relpath(p, root)] = hashlib.sha256(
                open(p, "rb").read()).hexdigest()
    return out


def main():
    r = run("verify")
    assert r.returncode == 0 and "verify PASS: 10 files" in r.stdout, r.stdout
    r = run("plan")
    assert r.returncode == 0 and "no [phone] number is claimed" in r.stdout
    assert "BLOCKED today" in r.stdout and "~15 min" in r.stdout
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "s707-pack")
        r1 = run("stage", "--out", out)
        assert r1.returncode == 0, r1.stderr
        h1 = tree_hashes(out)
        assert "phone-s554-pinning-prep/pin_prep.py" in h1
        assert "bench-s180-phone-pinning/pin_bench.py" in h1  # sibling import
        assert "s553/test_neon.c" in h1 and "s555/ids_pp128.txt" in h1
        r2 = run("stage", "--out", out)
        assert r2.returncode == 0 and "0 copied" in r2.stdout, r2.stdout
        assert tree_hashes(out) == h1, "second stage not byte-identical"
        # Tamper detection in staged tree.
        victim = os.path.join(out, "s553", "preflight.py")
        with open(victim, "ab") as f:
            f.write(b"# tamper\n")
        r3 = run("verify", "--root", out)
        assert r3.returncode == 1 and "MISMATCH" in r3.stdout, r3.stdout
    r = run("stage", "--out", "/sdcard/s707-pack")
    assert r.returncode == 2 and "noexec" in r.stderr, (r.returncode, r.stderr)
    print("s707 pack gate: PASS [VM t1] verify/stage-idempotent/noexec/plan")
    return 0


if __name__ == "__main__":
    sys.exit(main())
