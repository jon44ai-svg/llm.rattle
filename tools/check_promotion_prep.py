#!/usr/bin/env python3
"""s335 promotion execution prep gate (no promotion performed).

Verifies the exact state docs/PROMOTION-EXECUTION.md assumes:
shipped pointer still engine-v17, both promotable candidates
present with gen_sha pins in gates.txt, notebook specs carry
both candidates, and the decision/checklist docs exist.
Fails loudly if any pointer already flipped, so the execution
runbook cannot be applied twice or to a stale tree.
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
    check('ENGINE_DIR = \\"engine-v17\\"' in nb,
          "notebook ENGINE_DIR still engine-v17 (not yet promoted)", fails)
    readme = (ROOT / "README.md").read_text()
    check("`engine-v17/` — current shipped engine" in readme,
          "README shipped pointer still engine-v17", fails)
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
