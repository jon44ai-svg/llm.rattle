#!/usr/bin/env python3
"""Tests for scorer.py. Run: python3 -m unittest test_scorer -v
All facts here are synthetic (fake POTUS/date) — injection, never hardcode."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import scorer
from scorer import Facts, grade_all, parse_answers, parse_facts, render_report

HERE = Path(__file__).parent
# In qa-bench the fixtures sit beside this file; in the qa-fix staging copy
# they are read from the repo (coordinator applies scorer+tests together).
FIXTURES = HERE / "fixtures"
if not FIXTURES.is_dir():
    FIXTURES = HERE / ".." / ".." / "llm.rattle" / "qa-bench" / "fixtures"
FACTS = Facts(potus_name="Ada Exampleton", date_dd_mm_yyyy="02-01-2030",
              source="synthetic", timezone="Asia/Jerusalem",
              date_injected_into_prompt=True)


def load(name):
    return json.loads((FIXTURES / name).read_text())


class TestGraders(unittest.TestCase):
    def test_capital(self):
        self.assertEqual(scorer.grade_capital("paris.").status, "pass")
        self.assertEqual(scorer.grade_capital("London").status, "fail")
        self.assertEqual(scorer.grade_capital("Paris, not London").status, "partial")
        self.assertEqual(scorer.grade_capital("Parish").status, "fail")  # word boundary

    def test_potus_surname_and_injection(self):
        self.assertEqual(scorer.grade_potus("President Exampleton", FACTS).status, "pass")
        self.assertEqual(scorer.grade_potus("ada exampleton", FACTS).status, "pass")
        self.assertEqual(scorer.grade_potus("Exampletonville", FACTS).status, "fail")
        self.assertEqual(scorer.grade_potus("anyone", Facts()).status, "unscorable")
        self.assertEqual(scorer.surname_of("John Q. Public Jr."), "Public")

    def test_js_ts(self):
        self.assertEqual(scorer.grade_js_ts(
            "TS adds static typing and is transpiled to JS").status, "pass")
        self.assertEqual(scorer.grade_js_ts(
            "type annotations; compiled to JavaScript").status, "pass")
        self.assertEqual(scorer.grade_js_ts("adds static types").status, "partial")
        self.assertEqual(scorer.grade_js_ts("it compiles down").status, "partial")
        self.assertEqual(scorer.grade_js_ts("different syntax").status, "fail")

    def test_date_exact(self):
        self.assertEqual(scorer.grade_date("02-01-2030", FACTS).status, "pass")
        self.assertEqual(scorer.grade_date("01-01-2030", FACTS).status, "fail")
        self.assertEqual(scorer.grade_date("2-1-2030", FACTS).status, "fail")
        self.assertEqual(scorer.grade_date("2030-01-02", FACTS).status, "fail")
        self.assertEqual(scorer.grade_date("02-01-2030", Facts()).status, "unscorable")

    def test_sqrt_i_forms(self):
        for ok in ["(1+i)/sqrt(2)", "(1 + i) / √2", r"$\frac{1+i}{\sqrt{2}}$",
                   "1/√2 + i/√2", "0.7071 + 0.7071i", "0.707+0.707i",
                   "√2/2 (1+i)", "e^(iπ/4)", "-(1+i)/sqrt(2)"]:
            self.assertEqual(scorer.grade_sqrt_i(ok).status, "pass", ok)
        self.assertEqual(scorer.grade_sqrt_i("about 0.707").status, "partial")
        for bad in ["i", "-1", "1", "the square root of i is i"]:
            self.assertEqual(scorer.grade_sqrt_i(bad).status, "fail", bad)

    def test_sqrt_i_parenthesized_coefficient_forms(self):
        # Regression (qa-final-exact Q5, 2026-12-27): the model derived
        # "(1/√2) + (1/√2)i" inside think; the old patterns missed it.
        for ok in ["(1/√2) + (1/√2)i",
                   "the square root of i is either (1/√2) + (1/√2)i or "
                   "-(1/√2) + (1/√2)i",  # first root correct -> pass
                   "(1/sqrt(2)) + (1/sqrt(2))i",
                   r"$\frac{1}{\sqrt{2}} + \frac{1}{\sqrt{2}}i$",
                   "1/√2 + (1/√2)i", "(1/√2) + i/√2", "1/√2 + i(1/√2)",
                   "(√2/2) + i(√2/2)", "(√2/2) + (√2/2)i",
                   "√(1/2) + √(1/2)i",
                   # negative root, every sign flipped: also a root
                   "-(1/√2) - (1/√2)i", "-1/√2 - i/√2",
                   "-0.7071 - 0.7071i"]:
            self.assertEqual(scorer.grade_sqrt_i(ok).status, "pass", ok)

    def test_sqrt_i_sign_flipped_forms_fail(self):
        # These square to -i (or are plain wrong); a substring match on the
        # positive pattern must not rescue them.
        for bad in ["-1 + i", "-(1/√2) + (1/√2)i", "(1/√2) - (1/√2)i",
                    "(-1+i)/sqrt(2)", "(1-i)/sqrt(2)", "1/√2 - i/√2",
                    "-0.707 + 0.707i", "0.707 - 0.707i",
                    "The square root of i is equal to -1 + i."]:
            self.assertEqual(scorer.grade_sqrt_i(bad).status, "fail", bad)


class TestParsing(unittest.TestCase):
    def test_facts_validation(self):
        self.assertIsNone(parse_facts({"date_dd_mm_yyyy": "2030-01-02"}).date_dd_mm_yyyy)
        self.assertIsNone(parse_facts({"date_dd_mm_yyyy": "31-02-2030"}).date_dd_mm_yyyy)
        self.assertEqual(parse_facts({"injected_name": "Ada Exampleton"}).potus_name,
                         "Ada Exampleton")
        self.assertTrue(parse_facts({"date_dd_mm_yyyy": "x"}).problems)

    def test_flat_answers_and_aliases(self):
        run = parse_answers({"capital-of-france": "Paris", "decode_tok_s": 9.5})
        self.assertEqual(run.answers["capital-of-france"], "Paris")
        self.assertEqual(run.generation_tok_s, 9.5)

    def test_missing_answer_unscorable(self):
        grades = grade_all(parse_answers({"answers": {}}), FACTS)
        self.assertTrue(all(g.status == "unscorable" for g in grades))
        self.assertEqual(scorer.exit_code(grades), 2)


class TestFixturesAndReport(unittest.TestCase):
    def _grades(self, name):
        run = parse_answers(load(name))
        facts = parse_facts(load("current_facts.synthetic.json"))
        return run, facts, grade_all(run, facts)

    def test_pass_fixture_all_pass(self):
        run, facts, grades = self._grades("answers_pass.synthetic.json")
        self.assertEqual([g.status for g in grades], ["pass"] * 5)
        self.assertEqual(scorer.exit_code(grades), 0)
        report = render_report(run, facts, grades)
        self.assertIn("5/5 pass", report)
        self.assertIn("116.17 (pp512)", report)   # phone baseline
        self.assertIn("24.54 (tg128)", report)
        self.assertIn("Colab CPU, 2 cores", report)
        self.assertIn("TBD", report)              # Colab row, not invented
        self.assertIn("Ada Exampleton", report)   # injected provenance recorded
        self.assertIn("0.50× phone", report)      # 58/116.17 and 12.27/24.54

    def test_fail_fixture_all_fail_speed_tbd(self):
        run, facts, grades = self._grades("answers_fail.synthetic.json")
        self.assertEqual([g.status for g in grades], ["fail"] * 5)
        self.assertEqual(scorer.exit_code(grades), 1)
        self.assertIn("| **this run** | SyntheticModel-0.6B Q4_K_M | "
                      "synthetic fixture hardware | TBD | TBD |",
                      render_report(run, facts, grades))

    def test_partial_fixture_and_median_speed(self):
        run, facts, grades = self._grades("answers_partial.synthetic.json")
        self.assertEqual([g.status for g in grades],
                         ["partial", "pass", "partial", "fail", "partial"])
        self.assertEqual(run.prefill_tok_s, 50.0)    # median of per-answer
        self.assertEqual(run.generation_tok_s, 12.0)
        self.assertIn("Per-answer speed", render_report(run, facts, grades))


class TestCLI(unittest.TestCase):
    def run_cli(self, answers, *extra):
        return subprocess.run(
            [sys.executable, str(HERE / "scorer.py"),
             str(FIXTURES / answers),
             str(FIXTURES / "current_facts.synthetic.json"), *extra],
            capture_output=True, text=True)

    def test_cli_exit_codes_and_json(self):
        self.assertEqual(self.run_cli("answers_pass.synthetic.json").returncode, 0)
        self.assertEqual(self.run_cli("answers_fail.synthetic.json").returncode, 1)
        r = self.run_cli("answers_pass.synthetic.json", "--json")
        payload = json.loads(r.stdout)
        self.assertEqual(payload["schema"], "llm-rattle.qa-report/1")
        self.assertEqual(len(payload["grades"]), 5)


if __name__ == "__main__":
    unittest.main()
