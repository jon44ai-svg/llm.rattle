import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import harness as H

def fake(value, gen="abc123", extra=""):
    code = f"print('tok/s: {value}'); print('gen_sha: {gen}'); print({extra!r})"
    return [sys.executable, "-c", code]

class T(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.hyp = str(Path(self.tmp.name) / "hyp.md")
        Path(self.hyp).write_text("## Hypotheses\n- candidate 1.1x\n")
    def manifest(self, **over):
        m = {"schema": "bench-manifest/1", "name": "synthetic", "machine": "[VM t1]",
             "hypotheses": self.hyp, "rounds": 3, "warmup": 1,
             "shapes": [{"name": "pp128", "pp": 128, "tg": 0, "threads": 1}],
             "targets": [
                 {"name": "base", "adapter": "rattle-engine", "command": fake(100),
                  "pins": {"engine_sha": "deadbeef"}, "identity": {"expect_gen_sha": "abc123"}},
                 {"name": "cand", "adapter": "rattle-engine", "command": fake(110),
                  "identity": {"expect_gen_sha": "abc123"}}],
             "promotion": {"min_median_ratio": 1.03, "aa_tolerance": 0.02}}
        m.update(over); return m

    def test_synthetic_paired_ratio_exact_and_pass(self):
        r = H.run_manifest(self.manifest())
        s = r["shapes"]["pp128"]
        self.assertEqual(r["schema"], "bench-result/1")
        self.assertEqual(s["verdicts"]["cand"]["median_ratio"], 1.1)
        self.assertEqual(s["verdicts"]["cand"]["verdict"], "pass")
        self.assertEqual(s["aa_median_ratio"], 1.0)
        self.assertTrue(s["identity_ok"])
        self.assertEqual(r["manifest"]["targets"][0]["pins"]["engine_sha"], "deadbeef")
        json.dumps(r)  # result is JSON-serialisable, self-describing

    def test_interleaved_order_and_warmup_discarded(self):
        r = H.run_manifest(self.manifest())
        self.assertEqual(r["shapes"]["pp128"]["order"],  # rotated per round (s691)
                         ["base", "cand", "base__aa",
                          "cand", "base__aa", "base",
                          "base__aa", "base", "cand"])
        self.assertEqual(r["shapes"]["pp128"]["targets"]["cand"]["n"], 3)

    def test_identity_fail_blocks_speed_verdict(self):
        m = self.manifest()
        m["targets"][1]["command"] = fake(200, gen="ffffff")
        r = H.run_manifest(m)
        v = r["shapes"]["pp128"]["verdicts"]["cand"]
        self.assertEqual(v["verdict"], "identity-fail")
        self.assertEqual(v["median_ratio"], 2.0)  # ratio kept, verdict blocked

    def test_below_gate(self):
        m = self.manifest(); m["targets"][1]["command"] = fake(101)
        r = H.run_manifest(m)
        self.assertEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["verdict"], "below-gate")

    def test_machine_label_required(self):
        with self.assertRaises(H.BenchError): H.run_manifest(self.manifest(machine="VM t1"))
        with self.assertRaises(H.BenchError): H.run_manifest(self.manifest(machine=None))

    def test_hypotheses_required(self):
        with self.assertRaises(H.BenchError): H.run_manifest(self.manifest(hypotheses=None))
        bad = str(Path(self.tmp.name) / "bad.md"); Path(bad).write_text("no heading\n")
        with self.assertRaises(H.BenchError): H.run_manifest(self.manifest(hypotheses=bad))

    def test_cross_machine_refused(self):
        with self.assertRaises(H.BenchError):
            H.compare_results({"machine": "[VM t1]"}, {"machine": "[GH Actions t1]"})
        self.assertTrue(H.compare_results({"machine": "[VM t1]"}, {"machine": "[VM t1]"}))

    def test_ggml_adapter_parse(self):
        m = self.manifest()
        table = [sys.executable, "-c", "print('| qwen3 | 0.6B | CPU | 1 | pp128 | 120.50 ± 1.20 |')"]
        m["targets"] = [{"name": "ggml", "adapter": "ggml", "command": table},
                        {"name": "cand", "adapter": "generic",
                         "command": [sys.executable, "-c", "print('tok/s: 132.55')"],
                         "parse_regex": r"tok/s: (?P<value>[0-9.]+)"}]
        m["baseline"] = "ggml"
        r = H.run_manifest(m)
        self.assertAlmostEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["median_ratio"], 1.1, places=9)

    def test_bad_manifests_refused(self):
        with self.assertRaises(H.BenchError): H.run_manifest(self.manifest(schema="x"))
        m = self.manifest(); m["targets"] = m["targets"][:1]
        with self.assertRaises(H.BenchError): H.run_manifest(m)
        m = self.manifest(); m["targets"][0]["adapter"] = "nope"
        with self.assertRaises(H.BenchError): H.run_manifest(m)

    def test_shape_placeholders(self):
        m = self.manifest()
        cmd = [sys.executable, "-c", "import sys; print('tok/s:', sys.argv[1])", "{pp}"]
        m["targets"][0]["command"] = cmd
        m["targets"][1]["command"] = [sys.executable, "-c",
            "import sys; print('tok/s:', int(sys.argv[1])*1.1); print('gen_sha: abc123')", "{pp}"]
        # base has no gen_sha line here; drop its identity expectation
        m["targets"][0]["identity"] = {}
        r = H.run_manifest(m)
        self.assertEqual(r["shapes"]["pp128"]["targets"]["base"]["median"], 128.0)
        self.assertAlmostEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["median_ratio"], 1.1)

    def test_metric_shapes_ids_gen_lines_verify_info_gate(self):
        # Phase 2 extensions: per-metric parse, {ids}, gen_sha from gen
        # lines, verify_command, per-shape gate, gate=false -> info.
        ids = str(Path(self.tmp.name) / "ids.txt")
        Path(ids).write_text("1 2 3\n")
        eng = [sys.executable, "-c",
               "import sys; assert sys.argv[1]=='1,2,3';"
               "print('timing prefill_tok_s=60.0 decode_tok_s=30.0');"
               "print('gen 0 123 x'); print('gen 1 456 y')", "{ids}"]
        import hashlib
        sha = hashlib.sha256("123,456".encode()).hexdigest()[:12]
        m = self.manifest(warmup=0, rounds=2)
        m["shapes"] = [{"name": "pp128-pp", "pp": 128, "tg": 128, "metric": "pp",
                        "ids_file": ids, "min_median_ratio": 0.5},
                       {"name": "pp128-tg", "pp": 128, "tg": 128, "metric": "tg",
                        "ids_file": ids, "min_median_ratio": 2.0}]
        by = {"pp": r"prefill_tok_s=(?P<value>[0-9.]+)",
              "tg": r"decode_tok_s=(?P<value>[0-9.]+)"}
        for t, gate in ((m["targets"][0], True), (m["targets"][1], False)):
            t["command"] = eng; t["parse_regex_by_metric"] = by; t["gate"] = gate
            t["identity"] = {"expect_gen_sha": sha, "gen_sha_from_gen_lines": True,
                             "output_contains": "Paris"}
            t["verify_command"] = [sys.executable, "-c", "print('Paris')"]
        r = H.run_manifest(m)
        self.assertEqual(r["shapes"]["pp128-pp"]["targets"]["base"]["median"], 60.0)
        self.assertEqual(r["shapes"]["pp128-tg"]["targets"]["base"]["median"], 30.0)
        self.assertTrue(r["shapes"]["pp128-pp"]["identity_ok"])
        self.assertEqual(r["verify"]["base"]["identity_problems"], [])
        self.assertEqual(r["shapes"]["pp128-tg"]["verdicts"]["cand"]["verdict"], "info")

if __name__ == "__main__":
    unittest.main()
