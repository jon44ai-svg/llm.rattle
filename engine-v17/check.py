#!/usr/bin/env python3
"""Bit-identical check: engine-v17 logs vs engine-v15 logs,
simplify gate on build.log, think regression.

Strips volatile lines (timing/rss/chunk/step/quant,
repack/load/build seconds, v15/v17 banner) and diffs rest:
config, prompt ids, weights, gen ids, text, top5, checksum.
Pairs (v17 log here, same-named v15 log in ../archive/engine-v15):
Q1 chatml gen32 {repack, orig-drop} x {simd, --attn w
--debug}, pp128 --ids gen128 --attn w --debug {--chunk 128
repack, orig-drop}, tail13 first-13-ids gen16 --attn w
--debug both modes. These are empty-think / no-think-gen
trajectories: the mask fix must not perturb them, and
pair_fused must be bit-identical incl. --attn w checksum.
Think regression: run_q3_think_gen8.txt gen[0] == 151667.
Gate: ZERO simplify notes in build.log at all.
Bench gen_sha 6f9867799d6f pinned by bench.py.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V15 = os.path.join(HERE, "..", "archive", "engine-v15")
NAMES = [
    "run_q1_text.txt",
    "run_q1_origdefault.txt",
    "run_q1_wdebug_chunk128.txt",
    "run_q1_orig_wdebug.txt",
    "run_pp128gen128_wdebug_chunk128.txt",
    "run_pp128gen128_orig_wdebug.txt",
    "run_tail13_wdebug.txt",
    "run_tail13_orig_wdebug.txt",
]
VOLATILE = ("timing ", "rss ", "chunk ", "step ", "quant ",
            "v15 ", "v17 ")


def norm(path):
    out = []
    for ln in open(path).read().splitlines():
        if ln.startswith(VOLATILE):
            continue
        ln = re.sub(r"(repack_s|load_s|build_s)=[0-9.]+", r"\1=T", ln)
        out.append(ln)
    return out


def gen_ids(path):
    return [ln.split()[2] for ln in open(path) if ln.startswith("gen ")]


def gen_sha(path):
    gen = gen_ids(path)
    return hashlib.sha256(",".join(gen).encode()).hexdigest()[:12], len(gen)


def checksum(path):
    for ln in open(path):
        if ln.startswith("checksum "):
            return ln.split()[1]
    return None


def main():
    bad = 0
    log = open(os.path.join(HERE, "build.log")).read()
    notes = [ln for ln in log.splitlines() if "simplify" in ln]
    print(f"simplify notes in build.log: {len(notes)} total")
    for ln in notes:
        print(f"  {ln}")
    if notes:
        bad += 1
        print("FAIL simplify gate -- DO NOT SHIP")
    else:
        print("PASS simplify gate: zero simplify notes")
    for name in NAMES:
        a_path = os.path.join(HERE, name)
        b_path = os.path.join(V15, name)
        a, b = norm(a_path), norm(b_path)
        sha_a, n_a = gen_sha(a_path)
        sha_b, n_b = gen_sha(b_path)
        ok = a == b and sha_a == sha_b and n_a == n_b
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name} vs archive/engine-v15/{name}: "
              f"lines {len(a)}v{len(b)} gen_n={n_a} gen_sha={sha_a} "
              f"checksum={checksum(a_path)}")
        if a != b:
            for x, y in zip(a, b):
                if x != y:
                    print(f"  v17: {x}\n  v15: {y}")
                    break
    q3 = gen_ids(os.path.join(HERE, "run_q3_think_gen8.txt"))
    ok = len(q3) == 8 and q3[0] == "151667"
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'} think regression Q3 --think --gen 8: "
          f"gen={','.join(q3)} first={q3[0] if q3 else None} (want 151667)")
    print("CHECK PASS" if bad == 0 else f"CHECK FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
