#!/usr/bin/env python3
"""Offline tests for the Runpod bench workflow scripts (no network, no spend).

- runpod_ctl.py against a local mock of the Runpod REST v2 API whose
  exec endpoint runs the command locally (with /root mapped to a temp
  dir): create body + Idempotency-Key, cost refusal, wait, poll, the
  chunked base64 fetch with sha256 check, delete by id and by name.
- pod_bench.py helpers: pinning (one thread per core, SMT last),
  paired ratios, IQR, summaries.
- report.py: hypotheses check (config match) and the report's
  hypotheses-checked table.

Run: python3 -I bench-runpod/test_runpod_bench.py
"""
import http.server
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
CTL = os.path.join(HERE, "runpod_ctl.py")
REPORT = os.path.join(HERE, "report.py")
HYP = os.path.join(HERE, "hypotheses", "cpu3c-8-t124.md")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Mock:
    """Tiny stand-in for api.runpod.io/v2 (only what runpod_ctl uses)."""

    def __init__(self, root, cost=0.24):
        self.root, self.cost = root, cost
        self.pods, self.creates, self.deletes = {}, [], []
        mock = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, obj=None):
                raw = json.dumps(obj).encode() if obj is not None else b""
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n)) if n else None

            def do_POST(self):
                assert self.headers["Authorization"] == "Bearer test-key"
                if self.path == "/pods":
                    b = self.body()
                    mock.creates.append((b, self.headers.get("Idempotency-Key")))
                    pid = f"pod{len(mock.pods) + 1}"
                    mock.pods[pid] = {"id": pid, "name": b["name"], "status": "RUNNING",
                                      "cost": mock.cost, "dataCenterId": "EU-RO-1"}
                    return self.send(201, mock.pods[pid])
                if self.path.endswith("/exec"):
                    pid = self.path.split("/")[2]
                    if pid not in mock.pods:
                        return self.send(404, {"detail": "no pod"})
                    b = self.body()
                    cmd = [c.replace("/root", mock.root) for c in b["command"]]
                    r = subprocess.run(cmd, capture_output=True, text=True,
                                       timeout=b.get("timeoutSeconds", 20))
                    return self.send(200, {"stdout": r.stdout, "stderr": r.stderr,
                                           "exitCode": r.returncode, "timedOut": False,
                                           "truncated": len(r.stdout) > (1 << 20)})
                self.send(404, {})

            def do_GET(self):
                if self.path.startswith("/pods?"):
                    return self.send(200, {"pods": list(mock.pods.values()),
                                           "pagination": {"hasNextPage": False}})
                pid = self.path.split("/")[2]
                if pid in mock.pods:
                    return self.send(200, mock.pods[pid])
                self.send(404, {"detail": "not found"})

            def do_DELETE(self):
                pid = self.path.split("/")[2]
                mock.deletes.append(pid)
                if mock.pods.pop(pid, None) is None:
                    return self.send(404, {})
                self.send(204)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self):
        self.srv.shutdown()


class CtlTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.root = os.path.join(self.tmp, "podroot")
        os.makedirs(self.root)
        self.mock = Mock(self.root)
        self.env = dict(os.environ, RUNPOD_API_KEY="test-key", RUNPOD_API_BASE=self.mock.url,
                        GITHUB_OUTPUT=os.path.join(self.tmp, "gh_out"))
        self.idf = os.path.join(self.tmp, "pod_id")

    def tearDown(self):
        self.mock.close()
        shutil.rmtree(self.tmp)

    def ctl(self, *args, check=True):
        r = subprocess.run([sys.executable, "-I", CTL, *args], env=self.env,
                           capture_output=True, text=True, timeout=120)
        if check and r.returncode != 0:
            self.fail(f"runpod_ctl {args[0]} rc={r.returncode}\n{r.stdout}\n{r.stderr}")
        return r

    def create(self, **kw):
        return self.ctl("create", "--name", "rattle-bench-1-1", "--cpu", "cpu3c",
                        "--vcpu", "8", "--self-destruct-s", "3000", "--max-hourly",
                        kw.get("max_hourly", "0.60"), "--id-file", self.idf,
                        "--meta-file", os.path.join(self.tmp, "pod.json"),
                        check=kw.get("check", True))

    def test_create_body_has_self_destruct_and_idempotency(self):
        self.create()
        body, idem = self.mock.creates[0]
        self.assertEqual(idem, "rattle-bench-1-1")
        self.assertEqual(body["cpu"], {"id": "cpu3c", "vcpuCount": 8})
        self.assertEqual(body["entrypoint"], ["/bin/sh", "-c"])
        self.assertEqual(body["cmd"], ["sleep 3000"])
        self.assertEqual(body["restarts"], {"policy": "NEVER", "terminateOnExit": True})
        self.assertTrue(body["stopAt"].endswith("Z"))
        self.assertEqual(open(self.idf).read(), "pod1")
        self.assertIn("pod_id=pod1", open(self.env["GITHUB_OUTPUT"]).read())

    def test_cost_above_cap_is_refused_and_deleted(self):
        self.mock.cost = 9.99
        r = self.create(check=False)
        self.assertEqual(r.returncode, 2)
        self.assertEqual(self.mock.deletes, ["pod1"])
        self.assertEqual(self.mock.pods, {})

    def test_wait_poll_fetch_delete(self):
        self.create()
        self.ctl("wait", "--id-file", self.idf, "--timeout-s", "30")
        out = os.path.join(self.root, "out")
        os.makedirs(out)
        # a finished pod-side bench: log, results, and a file big enough
        # to need several 512 KiB fetch chunks
        open(os.path.join(out, "bench.log"), "w").write("line one\nline two\n")
        open(os.path.join(out, "EXIT"), "w").write("3\n")
        open(os.path.join(out, "results.json"), "w").write('{"verdict": "x"}')
        with open(os.path.join(out, "big.bin"), "wb") as f:
            f.write(os.urandom(1_300_000))
        r = self.ctl("poll", "--id-file", self.idf, "--deadline-s", "30", "--interval-s", "1")
        self.assertIn("line two", r.stdout)
        self.assertIn("bench_exit=3", open(self.env["GITHUB_OUTPUT"]).read())
        dest = os.path.join(self.tmp, "out.tgz")
        self.ctl("fetch", "--id-file", self.idf, "--dest", dest)
        x = os.path.join(self.tmp, "x")
        os.makedirs(x)
        subprocess.run(["tar", "xzf", dest, "-C", x], check=True)
        self.assertEqual(open(os.path.join(x, "out", "big.bin"), "rb").read(),
                         open(os.path.join(out, "big.bin"), "rb").read())
        self.ctl("delete", "--id-file", self.idf, "--name", "rattle-bench-1-1")
        self.assertEqual(self.mock.pods, {})

    def test_delete_by_name_without_id_file(self):
        self.create()
        os.remove(self.idf)
        self.mock.pods["podX"] = {"id": "podX", "name": "someone-else"}
        self.ctl("delete", "--name", "rattle-bench-1-1")
        self.assertEqual(list(self.mock.pods), ["podX"])  # only the exact name

    def test_start_bootstraps_and_poll_sees_exit(self):
        # a local repo stands in for GitHub; its pod_bench.py is a stub
        src = os.path.join(self.tmp, "src")
        os.makedirs(os.path.join(src, "bench-runpod"))
        open(os.path.join(src, "bench-runpod", "pod_bench.py"), "w").write(
            "import sys; print('STUB ARGS', sys.argv[1:]); sys.exit(3)\n")
        g = ["git", "-C", src, "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(["git", "init", "-q", src], check=True)
        subprocess.run(g + ["add", "-A"], check=True)
        subprocess.run(g + ["commit", "-qm", "stub"], check=True)
        sha = subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        subprocess.run(g + ["config", "uploadpack.allowReachableSHA1InWant", "true"],
                       check=True)
        self.create()
        self.ctl("start", "--id-file", self.idf, "--repo", "file://" + src,
                 "--sha", sha, "--", "--label", "runpod-cpu3c-8", "--threads", "1,2,4")
        r = self.ctl("poll", "--id-file", self.idf, "--deadline-s", "60", "--interval-s", "1")
        self.assertIn("STUB ARGS", r.stdout)
        self.assertIn("'--threads', '1,2,4'", r.stdout)
        self.assertIn("bench_exit=3", open(self.env["GITHUB_OUTPUT"]).read())

    def test_start_rejects_odd_args(self):
        self.create()
        r = self.ctl("start", "--id-file", self.idf, "--repo", "https://x/y.git",
                     "--sha", "a" * 40, "--", "--label", "x;rm -rf /", check=False)
        self.assertNotEqual(r.returncode, 0)
        r = self.ctl("start", "--id-file", self.idf, "--repo", "https://x/y.git",
                     "--sha", "main", check=False)
        self.assertNotEqual(r.returncode, 0)


class PodBenchTest(unittest.TestCase):
    def setUp(self):
        self.pb = load("pod_bench")

    def test_pins_one_thread_per_core_then_smt(self):
        info = {"physical_cores": [[17, 113], [39, 135], [74, 170], [81, 177]]}
        p = self.pb.pin_sets(info, [1, 2, 4, 8])
        self.assertEqual(p[1], {"cpus": "17", "smt": False})
        self.assertEqual(p[4], {"cpus": "17,39,74,81", "smt": False})
        self.assertEqual(p[8]["cpus"], "17,39,74,81,113,135,170,177")
        self.assertTrue(p[8]["smt"])
        with self.assertRaises(self.pb.Fail):
            self.pb.pin_sets(info, [16])

    def test_paired_and_summary(self):
        rows = []
        for j in range(1, 9):
            rows += [{"name": "A", "round": j, "pp": 100.0, "tg": 30.0, "rc": 0,
                      "steal_pct": 0.0, "load": "50"},
                     {"name": "A2", "round": j, "pp": 100.0 + j, "tg": 30.0, "rc": 0,
                      "steal_pct": 0.0, "load": "50"},
                     {"name": "G", "round": j, "pp": 200.0, "tg": 50.0 if j != 3 else 5.0,
                      "rc": 0, "steal_pct": 0.0, "load": "50"}]
        s = self.pb.summarize(1, rows, {"aa_v20": ("A", "A2"),
                                        "rattle_over_ggml": ("G", "A")})
        self.assertEqual(s["ratio"]["rattle_over_ggml"]["pp"]["median"], 0.5)
        self.assertEqual(s["aa"]["aa_v20"]["tg"]["iqr_pct"], 0.0)
        self.assertGreater(s["aa"]["aa_v20"]["pp"]["iqr_pct"], 0)
        self.assertEqual(s["contenders"]["G"]["tg"]["collapsed_runs"], 1)

    def test_parsers(self):
        e = self.pb.parse_engine("timing prefill_tokens=128 prefill_s=1 prefill_tok_s=112.5 "
                                 "decode_steps=127 decode_s=2 decode_tok_s=46.0\ngen 0 42\n")
        self.assertEqual((e["pp"], e["tg"]), (112.5, 46.0))
        g = self.pb.parse_ggml('loaded CPU backend from /w/libggml-cpu-zen4.so\n'
                               '[{"n_prompt":128,"n_gen":0,"avg_ts":245.0},'
                               '{"n_prompt":0,"n_gen":128,"avg_ts":70.9}]')
        self.assertEqual((g["pp"], g["tg"], g["backend"]), (245.0, 70.9, "libggml-cpu-zen4.so"))


    def test_harness_rows_translation(self):
        # Phase 3 (s713): bench-result/1 -> legacy t1 rows; G__aa -> G2,
        # pp/tg merged by (name, round), summarize/IQR gates unchanged.
        def entry(vals, sha=None):
            return {"rounds_detail": [
                {"value": v, "gen_sha": sha, "wall_s": 1.0, "loadavg1": 0.5}
                for v in vals]}
        result = {"schema": "bench-result/1", "shapes": {
            "pp128-pp": {"shape": {"metric": "pp"}, "targets": {
                "A": entry([60.0] * 5, "6f9867799d6f"),
                "A2": entry([61.0] * 5, "6f9867799d6f"),
                "G": entry([120.0] * 5), "G__aa": entry([121.0] * 5)}},
            "pp128-tg": {"shape": {"metric": "tg"}, "targets": {
                "A": entry([30.0] * 5, "6f9867799d6f"),
                "A2": entry([30.0] * 5, "6f9867799d6f"),
                "G": entry([40.0] * 5), "G__aa": entry([40.0] * 5)}}}}
        rows = self.pb.harness_rows(result)
        self.assertEqual(len(rows), 20)
        a1 = next(r for r in rows if r["name"] == "A" and r["round"] == 1)
        self.assertEqual((a1["pp"], a1["tg"], a1["gen_sha"], a1["rc"]),
                         (60.0, 30.0, "6f9867799d6f", 0))
        self.assertTrue(any(r["name"] == "G2" for r in rows))
        summ = self.pb.summarize(1, rows, {"aa_residue": ("A", "A2"),
                                           "aa_ggml": ("G", "G2"),
                                           "rattle_over_ggml": ("G", "A")})
        self.assertEqual(summ["ratio"]["rattle_over_ggml"]["pp"]["median"], 0.5)
        self.assertEqual(summ["aa"]["aa_residue"]["pp"]["iqr_pct"], 0.0)
        self.assertEqual(summ["contenders"]["A"]["rc_nonzero"], 0)

    def test_stack_rows_by_shape_and_metrics(self):
        # s701: pp128+pp512 groups split, residue__aa -> residue2,
        # stack ratios in report metrics (pp128 plain, pp512 suffixed).
        def entry(vals, sha=None):
            return {"rounds_detail": [
                {"value": v, "gen_sha": sha, "wall_s": 1.0, "loadavg1": 0.5}
                for v in vals]}
        shapes = {}
        for grp, base in (("pp128", 100.0), ("pp512", 80.0)):
            for met, scale in (("pp", 1.0), ("tg", 0.25)):
                shapes[f"{grp}-{met}"] = {"shape": {"metric": met}, "targets": {
                    "residue": entry([base * scale] * 5, "6f9867799d6f"),
                    "residue__aa": entry([base * scale] * 5, "6f9867799d6f"),
                    "stack": entry([base * scale * (1.2 if met == "pp" else 1.0)] * 5,
                                   "6f9867799d6f"),
                    "ggml": entry([base * scale * 1.4] * 5),
                    "ggml2": entry([base * scale * 1.4] * 5)}}
        groups = self.pb.harness_rows_by_shape({"shapes": shapes})
        self.assertEqual(sorted(groups), ["pp128", "pp512"])
        pairs = {"aa_residue": ("residue", "residue2"),
                 "aa_ggml": ("ggml", "ggml2"),
                 "stack_over_residue": ("residue", "stack"),
                 "rattle_over_ggml": ("ggml", "residue"),
                 "stack_over_ggml": ("ggml", "stack")}
        secs = {f"t1_{g}": self.pb.summarize(1, groups[g], pairs) for g in groups}
        rp = load("report")
        m = rp.metrics({"sections": secs, "gates": {}})
        self.assertEqual(m["stack_over_residue_t1_pp"], 1.2)
        self.assertEqual(m["stack_over_residue_t1_tg"], 1.0)
        self.assertEqual(m["stack_over_residue_t1_pp512_pp"], 1.2)
        self.assertAlmostEqual(m["ratio_t1_pp"], 1 / 1.4, places=4)
        self.assertEqual(m["aa_iqr_t1_pp"], 0.0)
        for metric in ("stack_over_residue_t1_pp", "stack_over_ggml_t1_tg",
                       "preflight_aa_iqr_max"):
            self.assertTrue(rp.KNOWN.fullmatch(metric), metric)


class ReportTest(unittest.TestCase):
    def run_report(self, *args):
        return subprocess.run([sys.executable, "-I", REPORT, *args],
                              capture_output=True, text=True)

    def test_check_matches_config(self):
        ok = self.run_report("check", "--hypotheses", HYP, "--cpu", "cpu3c",
                             "--vcpu", "8", "--threads", "1,2,4")
        self.assertEqual(ok.returncode, 0, ok.stderr)
        bad = self.run_report("check", "--hypotheses", HYP, "--cpu", "cpu5c",
                              "--vcpu", "8", "--threads", "1,2,4")
        self.assertNotEqual(bad.returncode, 0)

    def test_workflow_defaults_pass_the_hypotheses_check(self):
        # the dispatch defaults must name a hypotheses file whose config
        # matches them, or a default run would stop at the first step
        wf = open(os.path.join(HERE, "..", ".github", "workflows",
                               "runpod-bench.yml")).read()
        d = {}
        for k in ("cpu_flavor", "vcpu", "threads", "hypotheses", "data_center"):
            m = __import__("re").search(k + r":\n(?:\s+\w+:.*\n)*?\s+default: \"?([^\"\n]+)", wf)
            d[k] = m.group(1)
        self.assertEqual(d["threads"], "1")
        r = self.run_report("check", "--hypotheses", os.path.join(HERE, "..", d["hypotheses"]),
                            "--cpu", d["cpu_flavor"], "--vcpu", d["vcpu"],
                            "--threads", d["threads"], "--dc", d["data_center"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(d["data_center"], "EU-RO-1")
        # a file pinned to a data center refuses a run elsewhere
        r = self.run_report("check", "--hypotheses", os.path.join(HERE, "..", d["hypotheses"]),
                            "--cpu", d["cpu_flavor"], "--vcpu", d["vcpu"],
                            "--threads", d["threads"], "--dc", "US-CA-2")
        self.assertNotEqual(r.returncode, 0)

    def test_cpu_mismatch_warns(self):
        rp = load("report")
        self.assertIsNone(rp.cpu_check("EPYC 9655", "AMD EPYC 9655P 96-Core Processor"))
        self.assertIn("not comparable", rp.cpu_check("EPYC 9655", "AMD EPYC 7713 64-Core Processor"))
        self.assertIsNone(rp.cpu_check(None, "anything"))
        hyp = os.path.join(HERE, "hypotheses", "cpu3c-8-t1-eu-ro-1.md")
        with tempfile.TemporaryDirectory() as d:
            res = os.path.join(d, "results.json")
            json.dump({"machine": {"cpu_model": "AMD EPYC 7713 64-Core Processor",
                                   "avx512f": False},
                       "gates": {"ggml_backends": ["libggml-cpu-haswell.so"]},
                       "sections": {}}, open(res, "w"))
            out = os.path.join(d, "report.md")
            r = self.run_report("report", "--hypotheses", hyp, "--results", res, "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(r.stdout.startswith("::warning::pod CPU"), r.stdout[:200])
            md = open(out).read()
        self.assertIn("**CPU check:**", md)
        self.assertIn("AVX-512F False; ggml backend libggml-cpu-haswell.so", md)

    def test_report_fills_hypotheses_checked(self):
        res = {"label": "runpod-cpu3c-8", "verdict": "QUOTABLE", "gates": {
            "aa_iqr_max_pct": 2.1},
            "sections": {
                "t1": {"contenders": {"A": {"pp": {"median": 98.0, "min": 1, "max": 2,
                                                   "collapsed_runs": 0}},
                                      "G": {"pp": {"median": 210.0, "min": 1, "max": 2,
                                                   "collapsed_runs": 0}}},
                       "aa": {"aa_v20": {"pp": {"pair": "A2/A", "median": 1.0,
                                                "iqr_pct": 1.5}}},
                       "ratio": {"rattle_over_ggml": {"pp": {"pair": "A/G", "median": 0.4612,
                                                             "iqr_pct": 2.0},
                                                      "tg": {"pair": "A/G", "median": 0.70,
                                                             "iqr_pct": 2.0}}}},
                "t4": {"contenders": {"G": {"pp": {"median": 600.0, "min": 1, "max": 2,
                                                   "collapsed_runs": 0}}},
                       "aa": {"aa_ggml": {"tg": {"pair": "G2/G", "median": 1.0,
                                                 "iqr_pct": 9.0}}}, "ratio": {}}}}
        with tempfile.TemporaryDirectory() as d:
            rp = os.path.join(d, "results.json")
            json.dump(res, open(rp, "w"))
            out = os.path.join(d, "report.md")
            r = self.run_report("report", "--hypotheses", HYP, "--results", rp,
                                "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            md = open(out).read()
        self.assertIn("## Hypotheses checked", md)
        self.assertRegex(md, r"\| H1 \| ratio_t1_pp \| 0\.44\.\.0\.48 \| 0\.4612 .*\| held \|")
        self.assertRegex(md, r"\| H2 \| ratio_t1_tg .*\| failed \|")
        self.assertRegex(md, r"\| H4 \| aa_iqr_t4_tg .*\| held \|")
        self.assertRegex(md, r"\| H5 \| ggml_scaling_pp_t4 .*2\.857.*\| held \|")
        self.assertIn("[runpod-cpu3c-8 t1]", md)

    def test_report_without_results_still_writes(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "report.md")
            r = self.run_report("report", "--hypotheses", HYP, "--results",
                                os.path.join(d, "missing.json"), "--out", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("inconclusive", open(out).read())




class NoticeSurvivesTest(unittest.TestCase):
    def test_workflow_grep_matches_notice_title_form(self):
        # report.py emits "::notice title=runpod-bench::..."; the
        # workflow grep must pass that form (slot 3 s702: pattern
        # '^::(warning|notice)::' silently dropped it).
        import re
        wf = open(os.path.join(HERE, "..", ".github", "workflows",
                               "runpod-bench.yml")).read()
        m = re.search(r"grep -E '([^']+)'", wf)
        self.assertIsNotNone(m)
        self.assertRegex("::notice title=runpod-bench::verdict=x",
                         m.group(1))
        self.assertRegex("::warning::cpu mismatch", m.group(1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
