import json, subprocess, sys, tempfile, unittest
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
        vm = {"machine": "[VM EPYC-9D64 t1]", "environment": {"host": "EPYC-9D64"}}
        gh = {"machine": "[GH Actions Xeon-6975P-C t1]",
              "environment": {"host": "Xeon-6975P-C"}}
        with self.assertRaises(H.BenchError): H.compare_results(vm, gh)
        self.assertTrue(H.compare_results(vm, dict(vm)))

    def test_host_slug_and_label(self):
        self.assertEqual(H.host_slug("AMD EPYC 9D64 88-Core Processor"), "EPYC-9D64")
        self.assertEqual(H.host_slug("AMD EPYC 7D13 64-Core Processor"), "EPYC-7D13")
        self.assertEqual(H.host_slug("Intel(R) Xeon(R) Platinum 6975P-C"), "Xeon-6975P-C")
        self.assertIsNone(H.host_slug(None))
        self.assertEqual(H.machine_label("[VM t1]", "AMD EPYC 9D64 88-Core Processor"),
                         "[VM EPYC-9D64 t1]")
        self.assertEqual(H.machine_label("[GH Actions t1]", None),
                         "[GH Actions host-unknown t1]")
        self.assertEqual(H.machine_label("[VM EPYC-9D64 t1]",
                                         "AMD EPYC 9D64 88-Core Processor"),
                         "[VM EPYC-9D64 t1]")  # already stamped: unchanged

    def test_cross_host_and_legacy_unknown_host_refused(self):
        a = {"machine": "[VM EPYC-9D64 t1]", "environment": {"host": "EPYC-9D64"}}
        b = {"machine": "[VM EPYC-7D13 t1]", "environment": {"host": "EPYC-7D13"}}
        with self.assertRaisesRegex(H.BenchError, "inconclusive-host-change"):
            H.compare_results(a, b)
        legacy = {"machine": "[VM t1]"}  # pre-s717 result, no host recorded
        with self.assertRaisesRegex(H.BenchError, "unknown-host"):
            H.compare_results(a, legacy)
        with self.assertRaisesRegex(H.BenchError, "unknown-host"):
            H.compare_results(legacy, dict(legacy))  # not silently equal
        # host recoverable from environment.cpu or from the label alone
        c = {"machine": "[VM t1]",
             "environment": {"cpu": "AMD EPYC 9D64 88-Core Processor"}}
        self.assertTrue(H.compare_results(a, c))
        self.assertTrue(H.compare_results(a, {"machine": "[VM EPYC-9D64 t1]"}))

    def test_expect_host_mismatch_refused(self):
        orig = H.host_cpu
        H.host_cpu = lambda: "AMD EPYC 7D13 64-Core Processor"
        try:
            with self.assertRaisesRegex(H.BenchError, "host mismatch"):
                H.run_manifest(self.manifest(expect_host="EPYC-9D64"))
            r = H.run_manifest(self.manifest(expect_host="EPYC-7D13",
                                             warmup=0, rounds=1))
        finally:
            H.host_cpu = orig
        self.assertEqual(r["machine"], "[VM EPYC-7D13 t1]")
        self.assertEqual(r["machine_base"], "[VM t1]")
        self.assertEqual(r["host"], "EPYC-7D13")
        self.assertFalse(r["environment"]["host_changed"])

    def test_host_change_mid_run_inconclusive(self):
        cpus = iter(["AMD EPYC 9D64 88-Core Processor",
                     "AMD EPYC 7D13 64-Core Processor"])
        orig = H.host_cpu
        H.host_cpu = lambda: next(cpus)
        try:
            r = H.run_manifest(self.manifest(warmup=0, rounds=1))
        finally:
            H.host_cpu = orig
        self.assertTrue(r["environment"]["host_changed"])
        self.assertEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["verdict"],
                         "inconclusive-host-change")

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

    def test_phase3_equal_gen_sha_ignores_no_identity_targets(self):
        # s648 shape: two engines (gen_sha identity) + ggml (none).
        # require_equal_gen_sha must not fail on the ggml arm.
        m = self.manifest(warmup=0, rounds=2, identity={"require_equal_gen_sha": True})
        m["targets"].append({"name": "ggml", "adapter": "generic",
                             "command": fake(200), "gate": False})
        r = H.run_manifest(m)
        self.assertTrue(r["shapes"]["pp128"]["identity_ok"])
        self.assertEqual(r["shapes"]["pp128"]["verdicts"]["ggml"]["verdict"], "info")

    def test_phase3_identity_fail_beats_info(self):
        m = self.manifest(warmup=0, rounds=1)
        m["targets"][1]["gate"] = False
        m["targets"][1]["command"] = fake(110, gen="ffffff")
        r = H.run_manifest(m)
        self.assertEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["verdict"],
                         "identity-fail")

    def test_phase3_list_var_splice_and_var_substitution(self):
        m = self.manifest(warmup=0, rounds=1, machine="{machine}",
                          hypotheses="{hyp}", vars={"machine": "[VM t1]",
                          "hyp": self.hyp, "extra": ["--vnni", "auto"]})
        cmd = [sys.executable, "-c",
               "import sys; assert sys.argv[1:] == ['--vnni', 'auto'], sys.argv;"
               "print('tok/s: 100'); print('gen_sha: abc123')", "{extra}"]
        for t in m["targets"]: t["command"] = cmd
        r = H.run_manifest(m)
        self.assertEqual(r["machine_base"], "[VM t1]")
        self.assertTrue(r["machine"].startswith("[VM ") and r["machine"].endswith(" t1]"))
        self.assertTrue(r["shapes"]["pp128"]["identity_ok"])

    def test_phase3_cli_check_var_and_exit_on_identity(self):
        m = self.manifest(warmup=0, rounds=1)
        # below-gate candidate (ratio 1.1 < 2.0) but identity exact:
        # --exit-on identity must still exit 0, verdict exit must be 1.
        m["promotion"]["min_median_ratio"] = 2.0
        mp = str(Path(self.tmp.name) / "manifest.json")
        Path(mp).write_text(json.dumps(m))
        harness = str(Path(__file__).parent / "harness.py")
        chk = subprocess.run([sys.executable, harness, mp, "--check",
                              "--var", "model=/tmp/x.gguf"],
                             capture_output=True, text=True)
        self.assertEqual(chk.returncode, 0, chk.stderr)
        self.assertIn("manifest ok", chk.stdout)
        out = str(Path(self.tmp.name) / "result.json")
        ident = subprocess.run([sys.executable, harness, mp, "--out", out,
                                "--exit-on", "identity"],
                               capture_output=True, text=True)
        self.assertEqual(ident.returncode, 0, ident.stderr)
        self.assertEqual(json.loads(Path(out).read_text())["schema"],
                         "bench-result/1")
        verd = subprocess.run([sys.executable, harness, mp, "--out", out],
                              capture_output=True, text=True)
        self.assertEqual(verd.returncode, 1)

if __name__ == "__main__":
    unittest.main()
