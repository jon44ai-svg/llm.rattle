#!/usr/bin/env python3
"""s727 gate: synthetic qwen4exp fixture + reference + candidate.

Run: python3 -I qwen4-synth-gate/check.py   (repo root or this dir)

Standalone (no candidate): regenerates fixture.gguf, validates it
with loader-qwen4/qwen4_validate.py, verifies quantizers, reference
determinism/sanity, and negative controls. Missing candidate
(../engine-qwen4/engine_qwen4, lane s726) is reported plainly as
pass-with-note. With candidate: argmax exact every step, greedy
exact, max|dlogit| <= 1e-3 (README tolerance), negative controls
must reject nonzero, prefill mode probed if advertised.

llama.cpp cross-check: probe only by default (version + qwen4exp
strings); set QWEN4_GATE_LLAMA=1 to also run llama-server and
compare greedy (recorded manual verdict in README). Synthetic
gate, not real-model support, no speed claim.
"""
import importlib.util
import json
import math
import os
import random
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "loader-qwen4"))
sys.path.insert(0, os.path.join(REPO, "loader", "gguf"))

import fixture as fx  # noqa: E402
from gguf_ref import parse as gguf_parse  # noqa: E402
from qwen4_validate import Qwen4Error, validate  # noqa: E402

CANDIDATE = os.path.join(REPO, "engine-qwen4", "engine_qwen4")
LLAMA_DIR = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-b13368")
FAILURES = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {label}" + (f": {detail}" if detail
                                                  else ""))
    if not ok:
        FAILURES.append(label)
    return ok


def quantizer_roundtrips():
    rng = random.Random(727)
    cases = [
        (fx.Q8_0, [rng.gauss(0, 0.3) for _ in range(64)],
         lambda w: max(abs(v) for v in w) / 127.0),
        (fx.BF16, [rng.gauss(0, 1.0) for _ in range(64)],
         lambda w: max(abs(v) for v in w) * 2 ** -8 + 1e-30),
        (fx.IQ4_NL, [rng.gauss(0, 0.3) for _ in range(64)],
         lambda w: max(abs(v) for v in w) / 113.0 * 11.5),
        (fx.Q4_K, [rng.gauss(0, 0.3) for _ in range(512)],
         lambda w: 0.09 * (max(w) - min(w))),
        (fx.F32, [rng.gauss(0, 1.0) for _ in range(64)],
         lambda w: max(abs(v) for v in w) * 2 ** -23 + 1e-30),
    ]
    for tid, w, bound in cases:
        back = fx.dequantize(tid, fx.quantize(tid, w), len(w))
        err = max(abs(a - b) for a, b in zip(w, back))
        check(f"quantizer {fx.TYPE_NAME[tid]} roundtrip",
              err <= bound(w), f"max_err={err:.3e} bound={bound(w):.3e}")


def fixture_and_reference():
    _, model, data, tensors = fx.dequantized_model()
    path = os.path.join(HERE, "fixture.gguf")
    with open(path, "wb") as f:
        f.write(data)
    cfg = validate(data)
    check("validator accepts fixture",
          cfg.recurrent == (True, True, True, False)
          and cfg.ple_layer == 1 and not cfg.tied_embeddings
          and cfg.quant_types == ("BF16", "Q8_0") and cfg.vocab == 128,
          f"{len(data)} bytes tensors={len(tensors)} "
          f"quant_types={cfg.quant_types} ple_rows={cfg.ple_rows}")
    # Stored bytes dequantize to exactly the reference weights.
    g = gguf_parse(data)
    exact = True
    by_name = {t["name"]: t for t in tensors}
    for info in g.tensors:
        t = by_name[info.name]
        stored = fx.dequantize(info.type_id, g.tensor_bytes(info),
                               len(t["flat"]))
        want = fx.dequantize(t["type"], fx.quantize(t["type"], t["flat"]),
                             len(t["flat"]))
        exact = exact and stored == want and info.dims == t["dims"]
    check("fixture bytes dequantize to reference weights exact", exact)
    ref = fx.make_reference(data, model)
    ref2 = fx.make_reference(data, model)
    check("reference deterministic", ref == ref2)
    saved_path = os.path.join(HERE, "reference.json")
    if os.path.exists(saved_path):
        with open(saved_path) as f:
            saved = json.load(f)
        check("reference.json matches regeneration", saved == ref,
              f"sha256={ref['fixture_sha256'][:16]}")
    else:
        check("reference.json present", False, "run fixture.py")
    for run in ref["runs"]:
        gaps = [s["top1"] - s["top2"] for s in run["steps"]]
        check(f"reference prompt {run['prompt']} sane",
              len(set(run["generated"])) > 4 and min(gaps) > 2e-3,
              f"gen={run['generated']} min_top2_gap={min(gaps):.5f}")
    return data, ref


def negative_controls(data):
    trunc = data[:len(data) // 2]
    at = data.index(b"qwen4exp")  # general.architecture value
    wrong = data[:at] + b"qwen35xx" + data[at + 8:]
    for label, blob, needle in (
            ("truncated fixture", trunc, ""),
            ("wrong-arch fixture", wrong, "general.architecture")):
        try:
            validate(blob)
            check(f"validator rejects {label}", False, "accepted!")
        except Qwen4Error as e:
            check(f"validator rejects {label}", needle in str(e), str(e))
    return trunc, wrong


def parse_candidate(out):
    steps, vals, gen, checksum = [], {}, [], None
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "step" and len(p) >= 6:
            steps.append((int(p[1]), int(p[2]), int(p[3]),
                          float(p[4]), float(p[5])))
        elif p[0] == "vals" and len(p) >= 5:
            vals[(int(p[2]), int(p[3]))] = float(p[4])
        elif p[0] == "gen" and len(p) >= 3:
            gen.append(int(p[2]))
        elif p[0] == "checksum" and len(p) >= 2:
            checksum = float(p[1])
    return steps, vals, gen, checksum


def run_candidate(args, timeout=120):
    return subprocess.run([CANDIDATE] + args, capture_output=True,
                          text=True, timeout=timeout)


def candidate_gate(ref, trunc, wrong):
    if not os.path.isfile(CANDIDATE):
        print(f"NOTE candidate missing at {CANDIDATE} (lane s726); "
              "fixture+reference+validator only, candidate correctness "
              "NOT claimed")
        return
    fixture_path = os.path.join(HERE, "fixture.gguf")
    for run in ref["runs"]:
        csv = ",".join(str(t) for t in run["prompt"])
        r = run_candidate([fixture_path, csv, str(run["gen_count"])])
        if not check(f"candidate runs prompt {csv}", r.returncode == 0,
                     r.stderr.strip()[:200]):
            continue
        steps, vals, gen, checksum = parse_candidate(r.stdout)
        want_steps = [(s["pos"], s["in_tok"], s["argmax"])
                      for s in run["steps"]]
        got_steps = [(s[0], s[1], s[2]) for s in steps]
        max_d = 0.0
        for s in run["steps"]:
            for i, v in enumerate(s["logits"]):
                if (s["pos"], i) in vals:
                    max_d = max(max_d, abs(vals[(s["pos"], i)] - v))
        coverage = len(vals) == sum(len(s["logits"])
                                     for s in run["steps"])
        check(f"candidate argmax/gen exact prompt {csv}",
              got_steps == want_steps and gen == run["generated"],
              f"gen={gen}")
        check(f"candidate logits prompt {csv}",
              coverage and max_d <= fx.TOL_MAX_DLOGIT,
              f"max|dlogit|={max_d:.3e} tol={fx.TOL_MAX_DLOGIT:.0e} "
              f"vals_coverage={'full' if coverage else len(vals)} "
              f"checksum={checksum} ref={run['checksum']:.6f}")
    for label, blob in (("truncated", trunc), ("wrong-arch", wrong)):
        path = f"/tmp/qwen4-synth-gate-neg-{label}.gguf"
        with open(path, "wb") as f:
            f.write(blob)
        r = run_candidate([path, "2,10,20,30", "4"])
        check(f"candidate rejects {label}", r.returncode != 0,
              f"rc={r.returncode} {r.stderr.strip()[:160]}")
    # Prefill==decode equivalence: only if candidate advertises it.
    help_out = ""
    try:
        h = run_candidate(["--help"], timeout=30)
        help_out = h.stdout + h.stderr
    except Exception as e:  # noqa: BLE001
        help_out = str(e)
    if "prefill" in help_out.lower():
        csv = ",".join(str(t) for t in ref["runs"][0]["prompt"])
        r = run_candidate([fixture_path, csv,
                           str(ref["runs"][0]["gen_count"]), "--prefill"])
        _, _, gen, _ = parse_candidate(r.stdout)
        check("candidate prefill==decode gen",
              r.returncode == 0 and gen == ref["runs"][0]["generated"],
              f"rc={r.returncode} gen={gen}")
    else:
        print("NOTE candidate prefill mode not advertised in --help; "
              "prefill==decode equivalence not available")


def llama_probe(ref):
    cli = os.path.join(LLAMA_DIR, "llama-cli")
    lib = os.path.join(LLAMA_DIR, "libllama.so")
    if not os.path.isfile(cli):
        print(f"NOTE llama.cpp prebuilt not found at {LLAMA_DIR}")
        return
    v = subprocess.run([cli, "--version"], capture_output=True,
                       text=True, timeout=30)
    version = (v.stdout + v.stderr).strip().splitlines()
    n_arch = 0
    if os.path.isfile(lib):
        with open(lib, "rb") as f:
            n_arch = f.read().count(b"qwen4exp")
    print(f"NOTE llama.cpp {version[0] if version else '?'}; "
          f"qwen4exp strings in libllama.so: {n_arch}")
    if os.environ.get("QWEN4_GATE_LLAMA") != "1":
        print("NOTE llama greedy comparison recorded in README "
              "(set QWEN4_GATE_LLAMA=1 to rerun via llama-server)")
        return
    llama_server_compare(ref)


def llama_server_compare(ref):
    import time
    import urllib.request
    port = 18099
    proc = subprocess.Popen(
        [os.path.join(LLAMA_DIR, "llama-server"), "-m",
         os.path.join(HERE, "fixture.gguf"), "--port", str(port),
         "-t", "1", "--no-warmup"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        for run in ref["runs"]:
            body = json.dumps({
                "prompt": run["prompt"], "n_predict": run["gen_count"],
                "temperature": 0, "ignore_eos": True,
                "return_tokens": True}).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                got = json.load(resp)["tokens"]
            agree = 0
            for a, b in zip(got, run["generated"]):
                if a != b:
                    break
                agree += 1
            print(f"NOTE llama greedy prompt {run['prompt']}: "
                  f"agree {agree}/{len(run['generated'])} "
                  f"llama={got} ref={run['generated']}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    quantizer_roundtrips()
    data, ref = fixture_and_reference()
    trunc, wrong = negative_controls(data)
    candidate_gate(ref, trunc, wrong)
    llama_probe(ref)
    if FAILURES:
        print(f"check FAILED: {FAILURES}")
        return 1
    print("check ok: synthetic qwen4exp gate "
          "(candidate status noted above; no speed claim)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
