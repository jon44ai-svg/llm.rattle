import hashlib, json, struct, subprocess, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import harness as H

def make_elf(path, text=b"\x90" * 64, rodata=b"/canonical/path/engine.rt"):
    """Minimal ELF64 LE with .text + .rodata + .shstrtab (s722 fixtures)."""
    strs = b"\0.text\0.rodata\0.shstrtab\0"
    ehdr_size, shentsize = 64, 64
    text_off = ehdr_size
    ro_off = text_off + len(text)
    str_off = ro_off + len(rodata)
    shoff = str_off + len(strs)
    def sh(name, typ, off, size):
        return struct.pack("<IIQQQQIIQQ", name, typ, 0, 0, off, size, 0, 0, 1, 0)
    ehdr = bytearray(ehdr_size)
    ehdr[:4] = b"\x7fELF"; ehdr[4] = 2; ehdr[5] = 1
    struct.pack_into("<Q", ehdr, 0x28, shoff)
    struct.pack_into("<HHH", ehdr, 0x3A, shentsize, 4, 3)
    data = bytes(ehdr) + text + rodata + strs
    data += sh(0, 0, 0, 0) + sh(1, 1, text_off, len(text)) \
        + sh(7, 1, ro_off, len(rodata)) + sh(15, 3, str_off, len(strs))
    Path(path).write_bytes(data)
    return data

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

    # --- s722: parity bands + source/.text pins ---
    def parity_manifest(self, cand_value=107.9, **over):
        m = self.manifest(warmup=0, rounds=3)
        m["shapes"] = [{"name": "pp128-pp", "pp": 128, "tg": 128,
                        "threads": 1, "metric": "pp"}]
        m["targets"][0]["command"] = fake(100)
        m["targets"][1]["command"] = fake(cand_value)
        m["targets"][1]["gate"] = False
        m["parity_bands"] = [{"numerator": "cand", "denominator": "base",
                              "metric": "pp", "centre": 1.079, "tolerance": 0.03,
                              "host": "EPYC-9D64",
                              "provenance": "s717 1.0786/1.0789, s722"}]
        m.update(over); return m

    def with_host(self, cpu, fn):
        orig = H.host_cpu; H.host_cpu = lambda: cpu
        try: return fn()
        finally: H.host_cpu = orig

    def test_s722_parity_pass_and_fail(self):
        r = self.with_host("AMD EPYC 9D64 88-Core Processor",
                           lambda: H.run_manifest(self.parity_manifest()))
        p = r["shapes"]["pp128-pp"]["parity"][0]
        self.assertEqual(p["verdict"], "parity-pass")
        self.assertAlmostEqual(p["median_ratio"], 1.079, places=9)
        self.assertEqual(r["machine"], "[VM EPYC-9D64 t1]")
        # retired original centre value now fails the re-registered band
        r = self.with_host("AMD EPYC 9D64 88-Core Processor",
                           lambda: H.run_manifest(self.parity_manifest(99.52)))
        self.assertEqual(r["shapes"]["pp128-pp"]["parity"][0]["verdict"],
                         "parity-fail")

    def test_s722_parity_host_scoped_and_aa_gated(self):
        r = self.with_host("AMD EPYC 7D13 64-Core Processor",
                           lambda: H.run_manifest(self.parity_manifest()))
        self.assertEqual(r["shapes"]["pp128-pp"]["parity"][0]["verdict"],
                         "not-applicable-host")
        # A/A out of tolerance: parity is inconclusive, never a pass.
        # Baseline alternates via a counter file so __aa differs.
        counter = str(Path(self.tmp.name) / "n.txt"); Path(counter).write_text("0")
        code = (f"p={counter!r}; n=int(open(p).read()); open(p,'w').write(str(n+1));"
                "print('tok/s:', 100 if n % 2 == 0 else 110); print('gen_sha: abc123')")
        m = self.parity_manifest()
        m["targets"][0]["command"] = [sys.executable, "-c", code]
        r = self.with_host("AMD EPYC 9D64 88-Core Processor",
                           lambda: H.run_manifest(m))
        s = r["shapes"]["pp128-pp"]
        self.assertFalse(s["aa_ok"])
        self.assertEqual(s["parity"][0]["verdict"], "inconclusive-aa")

    def test_s722_parity_band_validation(self):
        m = self.parity_manifest()
        m["parity_bands"][0]["numerator"] = "nope"
        with self.assertRaises(H.BenchError): H.normalize_manifest(m)
        m = self.parity_manifest(); m["parity_bands"][0]["tolerance"] = 0
        with self.assertRaises(H.BenchError): H.normalize_manifest(m)

    def pin_target(self, binary, data, source_text="engine source\n"):
        src = str(Path(self.tmp.name) / "engine.rt")
        Path(src).write_text(source_text)
        return {"name": "cand", "binary": binary, "pins": {
            "source_file": src,
            "source_sha256": hashlib.sha256(source_text.encode()).hexdigest(),
            "source_build_path": "/canonical/path/engine.rt",
            "bin_sha256_canonical": hashlib.sha256(data).hexdigest(),
            "text_sha256": hashlib.sha256(b"\x90" * 64).hexdigest()}}

    def test_s722_pin_classes(self):
        canon = str(Path(self.tmp.name) / "canon")
        data = make_elf(canon)
        self.assertEqual(H.elf_text_sha256(canon),
                         (hashlib.sha256(b"\x90" * 64).hexdigest(), 64))
        self.assertEqual(H.verify_pins(self.pin_target(canon, data))["class"],
                         "exact")
        # same .text, different embedded path (s721): path-only
        other = str(Path(self.tmp.name) / "other")
        make_elf(other, rodata=b"/tmp/copy/engine.rt\0\0\0\0\0\0")
        v = H.verify_pins(self.pin_target(other, data))
        self.assertEqual(v["class"], "path-only"); self.assertTrue(v["source_ok"])
        # different .text: code-mismatch
        changed = str(Path(self.tmp.name) / "changed")
        make_elf(changed, text=b"\xcc" * 64)
        self.assertEqual(H.verify_pins(self.pin_target(changed, data))["class"],
                         "code-mismatch")
        # changed in-tree source: source-mismatch
        t = self.pin_target(canon, data)
        Path(t["pins"]["source_file"]).write_text("tampered\n")
        self.assertEqual(H.verify_pins(t)["class"], "source-mismatch")
        # missing / unverifiable
        self.assertEqual(H.verify_pins(self.pin_target("/nope/bin", data))["class"],
                         "missing-binary")
        self.assertEqual(H.verify_pins({"name": "x", "pins": {}})["class"],
                         "unverifiable")
        self.assertIsNone(H.elf_text_sha256(self.hyp))

    def test_s722_code_mismatch_blocks_verdict_path_only_does_not(self):
        canon = str(Path(self.tmp.name) / "canon"); data = make_elf(canon)
        for binary, expect in ((canon, "pass"),):
            m = self.manifest(warmup=0, rounds=1)
            m["targets"][1].update(self.pin_target(binary, data))
            r = H.run_manifest(m)
            self.assertEqual(r["pin_verification"]["cand"]["class"], "exact")
            self.assertEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["verdict"],
                             expect)
        other = str(Path(self.tmp.name) / "other")
        make_elf(other, rodata=b"/tmp/copy/engine.rt\0\0\0\0\0\0")
        m = self.manifest(warmup=0, rounds=1)
        m["targets"][1].update(self.pin_target(other, data))
        r = H.run_manifest(m)
        self.assertEqual(r["pin_verification"]["cand"]["class"], "path-only")
        self.assertEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["verdict"], "pass")
        changed = str(Path(self.tmp.name) / "changed")
        make_elf(changed, text=b"\xcc" * 64)
        m = self.manifest(warmup=0, rounds=1)
        m["targets"][1].update(self.pin_target(changed, data))
        r = H.run_manifest(m)
        self.assertEqual(r["pin_verification"]["cand"]["class"], "code-mismatch")
        self.assertFalse(r["shapes"]["pp128"]["identity_ok"])
        self.assertEqual(r["shapes"]["pp128"]["verdicts"]["cand"]["verdict"],
                         "identity-fail")

    def test_vendored_version_stamp(self):
        # s731 Phase 4: harness.py is a byte-identical vendored copy of
        # agent-tools bench-harness; VERSION stamp must match the file.
        here = Path(__file__).parent
        stamp = (here / "VERSION").read_text()
        self.assertIn(f"bench-harness {H.VERSION}", stamp)
        digest = hashlib.sha256((here / "harness.py").read_bytes()).hexdigest()
        self.assertIn(f"sha256: {digest}", stamp)
        r = H.run_manifest(self.manifest(warmup=0, rounds=1))
        self.assertEqual(r["harness_version"], H.VERSION)


if __name__ == "__main__":
    unittest.main()
