#!/usr/bin/env python3
"""Promotion gate: s335 prep, flipped to post-promotion s428.

Verifies the promoted state: shipped pointer is
engine-v19-kvauto (Jon option B+, 2026-12-28, opt-in
--kv auto T=4096), candidate dirs present with gen_sha pins
in gates.txt, notebook specs carry both candidates, and the
decision/checklist docs exist. Fails loudly if the pointer
regresses to engine-v17 without a rollback decision.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
F32_PIN = "6f9867799d6f"
F16_PIN = "4a9dee8c4031"
CANDIDATES = ["engine-v19-optstrict-kvguard", "engine-v19-kvauto"]


def check(cond, msg, fails):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def main():
    fails = []
    nb = (ROOT / "notebooks/llm-rattle-bench-colab.ipynb").read_text()
    check('ENGINE_DIR = \\"engine-v19-kvauto\\"' in nb,
          "notebook ENGINE_DIR is engine-v19-kvauto (promoted s428)", fails)
    readme = (ROOT / "README.md").read_text()
    check("`engine-v19-kvauto/` — current shipped engine" in readme,
          "README shipped pointer is engine-v19-kvauto (s428)", fails)
    for cand in CANDIDATES:
        d = ROOT / cand
        check(all((d / f).exists() for f in
                  ["engine.rt", "check.py", "gates.txt", "README.md"]),
              f"{cand} complete (engine.rt/check.py/gates/README)", fails)
        gates = (d / "gates.txt").read_text() if (d / "gates.txt").exists() else ""
        check(F32_PIN in gates and F16_PIN in gates,
              f"{cand} gates.txt pins f32 {F32_PIN} + f16 {F16_PIN}", fails)
        check(cand in nb, f"notebook specs include {cand} (rule 11)", fails)
    for doc in ["docs/PROMOTION-DECISION.md", "docs/PROMOTION-CHECKLIST.md",
                "docs/PROMOTION-EXECUTION.md", "docs/RELEASE-v19-candidate.md"]:
        check((ROOT / doc).exists(), f"{doc} exists", fails)
    print("ALL PASS" if not fails else f"{len(fails)} FAILURES")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
