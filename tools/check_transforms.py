#!/usr/bin/env python3
"""Transform smoke check (s211): live engine-v19-kvauto + decode2 (v18/v19 stages archived S4b/S4c, loaded via archive/)
transform.py still applies cleanly to pristine engine-v17, is
deterministic, and reproduces its committed engine.rt byte-for-byte.

Dry: each transform.py is copied into a temp tree that mirrors the
repo layout (engine-v17 and sibling engine dirs symlinked read-only
in effect -- transforms only read them), and run there as a
subprocess, twice. Nothing in the repo is written. This works for
both main()-style and script-style transforms (engine-v18-ppl) and
for the v19 stacks, which import sibling transforms via ROOT.

Anchor assertions inside the transforms are the check -- if
engine-v17/engine.rt drifts so an anchor no longer matches exactly
once, the transform raises and this fails. Two runs compared =
idempotence/determinism (generation is a pure function of v17);
comparison against the committed engine.rt catches a transform
edited without regenerating, or a committed engine.rt hand-edited
away from its transform.

No model, no compiler: pure Python, runs in the CI python job.
Exit 0 iff all transforms pass; failures are listed, not raised
past the first, so one CI run shows every broken anchor.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def transform_dirs():
    return sorted(
        d for d in os.listdir(ROOT)
        if (d.startswith("engine-v18") or d.startswith("engine-v19"))
        and os.path.isfile(os.path.join(ROOT, d, "transform.py"))
        and os.path.isfile(os.path.join(ROOT, d, "engine.rt")))


def run_once(name, td, tag):
    """Run name/transform.py in a mirrored temp tree; return bytes."""
    tree = os.path.join(td, f"{name}-{tag}")
    os.makedirs(os.path.join(tree, name))
    # Mirror layout: v17 source + sibling dirs (v19 stacks import
    # sibling transforms and read their engine.rt inputs).
    for d in os.listdir(ROOT):
        if (d.startswith("engine-") or d == "archive") and d != name:
            os.symlink(os.path.join(ROOT, d), os.path.join(tree, d))
    shutil.copy(os.path.join(ROOT, name, "transform.py"),
                os.path.join(tree, name, "transform.py"))
    proc = subprocess.run(
        [sys.executable, os.path.join(tree, name, "transform.py")],
        capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(tail[-1] if tail else f"exit {proc.returncode}")
    with open(os.path.join(tree, name, "engine.rt"), "rb") as f:
        return f.read()


def check(name, td):
    committed = open(os.path.join(ROOT, name, "engine.rt"), "rb").read()
    first = run_once(name, td, "1")
    second = run_once(name, td, "2")
    if first != second:
        return "non-deterministic: two runs differ"
    if first != committed:
        return ("drift: regenerated sha256=%s != committed engine.rt "
                "sha256=%s (regenerate via transform.py or revert "
                "the hand edit)" % (
                    hashlib.sha256(first).hexdigest()[:12],
                    hashlib.sha256(committed).hexdigest()[:12]))
    return None


def main():
    names = transform_dirs()
    if not names:
        print("FAIL: no engine-v19* transforms found")
        return 1
    failures = []
    with tempfile.TemporaryDirectory(prefix="check-transforms-") as td:
        for name in names:
            try:
                err = check(name, td)
            except Exception as e:  # anchor assert, timeout, IO
                err = f"{type(e).__name__}: {e}"
            print(f"{'FAIL' if err else 'ok  '} {name}"
                  + (f": {err}" if err else ""))
            if err:
                failures.append(name)
    print(f"{len(names) - len(failures)}/{len(names)} transforms ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
