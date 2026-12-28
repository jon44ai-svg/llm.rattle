#!/usr/bin/env python3
"""Promotion gate: s335 prep, s428 kvauto, s660 decode2, s416 v20, s687 residue.

Verifies the promoted state: shipped pointer is
engine-v20-residue (Jon, 2026-12-28 21:51 IST, foreign-C VNNI
TUs UNPROVED, default --vnni auto), previous shipped +
candidate dirs present with gen_sha pins in gates.txt,
notebook specs carry them, and the decision/checklist docs
exist. Fails loudly if the pointer regresses without a
rollback decision.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
F32_PIN = "6f9867799d6f"
F16_PIN = "4a9dee8c4031"
CANDIDATES = ["engine-v19-kvauto-decode2", "engine-v20-vnni",
              "engine-v20-residue"]


def check(cond, msg, fails):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def main():
    fails = []
    nb = (ROOT / "notebooks/llm-rattle-bench-colab.ipynb").read_text()
    check('ENGINE_DIR = \\"engine-v20-residue\\"' in nb,
          "notebook ENGINE_DIR is engine-v20-residue (promoted s687)", fails)
    readme = (ROOT / "README.md").read_text()
    check("`engine-v20-residue/` — current shipped engine" in readme,
          "README shipped pointer is engine-v20-residue (s687)", fails)
    for cand in CANDIDATES:
        d = ROOT / cand
        check(all((d / f).exists() for f in
                  ["engine.rt", "check.py", "gates.txt", "README.md"]),
              f"{cand} complete (engine.rt/check.py/gates/README)", fails)
        gates = (d / "gates.txt").read_text() if (d / "gates.txt").exists() else ""
        check(F32_PIN in gates and F16_PIN in gates,
              f"{cand} gates.txt pins f32 {F32_PIN} + f16 {F16_PIN}", fails)
        check(cand in nb, f"notebook specs include {cand} (rule 11)", fails)
    for doc in ["docs/archive/PROMOTION-DECISION.md", "docs/archive/PROMOTION-CHECKLIST.md",
                "docs/archive/PROMOTION-EXECUTION.md", "docs/archive/RELEASE-v19-candidate.md",
                "docs/archive/PROMOTION-CHECKLIST-DECODE2-S547.md",
                "docs/PROMOTION-RESIDUE-S687.md"]:
        check((ROOT / doc).exists(), f"{doc} exists", fails)
    print("ALL PASS" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
