#!/usr/bin/env python3
"""s707 phone bench pack: plan / verify / stage (prep only).

Ties the archived phone prep dirs (s553 preflight, s554 ggml pinning,
s555 fair harness, s180 pinning helpers, NEON oracle) into one
hash-pinned pack against shipped engine-v20-residue. Execution is
Jon-gated (realme device time); this script never benches anything.
Termux rules: stdlib only, no /tmp, no shebang execution (run via
`python3 pack.py ...` or `zsh run.zsh ...`), outputs under ~/s707-out.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "manifest.json")

STEPS = [
    ("0 stage", "python3 pack.py stage --out $HOME/s707-pack", 1,
     "idempotent; re-run reports already-current"),
    ("1 preflight", "cd $HOME/s707-pack/s553 && zsh run.zsh check", 1,
     "expect READY_NEON_ONLY / BLOCKED_ENGINE_X86_ONLY (<10 s); "
     "MISSING_INPUT names the exact path to fix"),
    ("2 neon oracle", "cd $HOME/s707-pack/s553 && zsh run.zsh neon", 2,
     "clang -march=armv8.2-a+dotprod exact vs scalar oracle; "
     "any mismatch stops the lane"),
    ("3 ggml pinning smoke",
     "cd $HOME/s707-pack/phone-s554-pinning-prep && zsh run.zsh probe "
     "&& zsh run.zsh go1", 3,
     "9 ggml arms pp128/tg128 -ngl 0, paired ratios; plugged in, "
     "Termux foreground, no parallel build/bench"),
    ("4 ggml pinning full (optional)",
     "cd $HOME/s707-pack/phone-s554-pinning-prep && zsh run.zsh go", 6,
     "3 rounds, resumes finished arms; skip if thermal/battery low"),
    ("5 engine arms (BLOCKED today)",
     "cd $HOME/s707-pack/s555 && zsh run.zsh plan", 1,
     "engine is x86-only until aarch64 rattle codegen exists (s553); "
     "plan only, do not attempt a build"),
    ("6 send back", "copy ~/s553-out/summary.json, ~/s554-out/results.jsonl "
     "+ summary.txt, neon-result.txt if present", 1,
     "fill RESULTS-TEMPLATE.md; label every number [phone tN]"),
]


def load_manifest():
    with open(MANIFEST) as f:
        return json.load(f)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def repo_root():
    parent = os.path.dirname(HERE)
    return parent if os.path.isdir(os.path.join(parent, "archive")) else HERE


def cmd_plan(_args):
    m = load_manifest()
    print(f"s707 phone bench pack (prep only; execution = Jon device time)")
    print(f"shipped engine {m['pins']['shipped_engine']} gen_sha f32 "
          f"{m['pins']['gen_sha_f32']} f16 {m['pins']['gen_sha_f16']}")
    print(f"model {m['pins']['model_file']} {m['pins']['model_bytes']} B "
          f"sha256 {m['pins']['model_sha256']}")
    total = 0
    for name, cmd, minutes, note in STEPS:
        total += minutes
        print(f"[{name}] ~{minutes} min phone\n  {cmd}\n  {note}")
    print(f"total ggml-only path ~{total} min phone time (<=15 gate); "
          "no [phone] number is claimed by this pack")
    return 0


def cmd_verify(args):
    m = load_manifest()
    root = args.root or repo_root()
    bad = 0
    for e in m["files"]:
        src = os.path.join(root, e["src"])
        staged = os.path.join(root, e["staged"])
        path = src if os.path.exists(src) else staged
        if not os.path.exists(path):
            print(f"MISSING {e['src']} (also not staged at {e['staged']})")
            bad += 1
            continue
        got = sha256(path)
        if got != e["sha256"]:
            print(f"MISMATCH {e['src']}: expected {e['sha256']} got {got}")
            bad += 1
        else:
            print(f"ok {e['src']}")
    if bad:
        print(f"verify FAIL: {bad} file(s) missing/mismatched")
        return 1
    print(f"verify PASS: {len(m['files'])} files at pinned sha256")
    return 0


def cmd_stage(args):
    out = os.path.abspath(os.path.expanduser(args.out))
    if out.startswith(("/sdcard", "/storage")):
        print(f"error: {out} is noexec storage; stage under Termux home",
              file=sys.stderr)
        return 2
    root = repo_root()
    m = load_manifest()
    copied = current = 0
    for e in m["files"]:
        src = os.path.join(root, e["src"])
        if not os.path.exists(src):
            print(f"error: missing source {e['src']}", file=sys.stderr)
            return 1
        if sha256(src) != e["sha256"]:
            print(f"error: hash mismatch {e['src']} (run verify)",
                  file=sys.stderr)
            return 1
        dst = os.path.join(out, e["staged"])
        if os.path.exists(dst) and sha256(dst) == e["sha256"]:
            current += 1
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(src, dst)
        copied += 1
    for extra in ("manifest.json", "bench-manifest.json", "pack.py",
                  "run.zsh", "RESULTS-TEMPLATE.md", "README.md"):
        src = os.path.join(HERE, extra)
        dst = os.path.join(out, extra)
        if os.path.exists(dst) and sha256(dst) == sha256(src):
            current += 1
            continue
        os.makedirs(out, exist_ok=True)
        shutil.copyfile(src, dst)
        copied += 1
    print(f"staged to {out}: {copied} copied, {current} already-current")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("plan")
    v = sub.add_parser("verify")
    v.add_argument("--root", default=None)
    s = sub.add_parser("stage")
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"plan": cmd_plan, "verify": cmd_verify,
            "stage": cmd_stage}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
