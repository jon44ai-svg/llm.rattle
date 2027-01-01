#!/usr/bin/env python3
"""s736 gate: Qwen4 all-F32 trunk diff vs llama b13368 at pos1.

Rebuilds the s727 fixture all-F32 in a temp dir, dumps llama
per-tensor intermediates at pos0/pos1 via dump.cpp (libllama
cb_eval), compares against s115, and checks the fix: RoPE pairing
is NEOX half-split (ggml MROPE/IMROPE), not interleaved.
Synthetic only. Run: python3 -I trunk-qwen4-s736/check.py
"""
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "qwen4-synth-gate"))
import fixture as fx  # noqa: E402

LLAMA_DIR = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-b13368")
LLAMA_SRC = os.path.expanduser("~/workspace/llama.cpp-b13368")
PROMPTS = [[2, 10, 20, 30], [2, 7, 99, 5, 64, 1]]
FAILURES = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {label}"
          + (f": {detail}" if detail else ""))
    if not ok:
        FAILURES.append(label)
    return ok


def rope_interleaved(x, pos, c):
    """Pre-s736 s115 pairing, for reproduction only."""
    out = list(x)
    rd = c["rope_dim"]
    for i in range(rd // 2):
        ang = pos * c["rope_base"] ** (-2.0 * i / rd)
        ca, sa = math.cos(ang), math.sin(ang)
        a, b = x[2 * i], x[2 * i + 1]
        out[2 * i] = a * ca - b * sa
        out[2 * i + 1] = a * sa + b * ca
    return out


def logprobs(v):
    mx = max(v)
    lse = mx + math.log(sum(math.exp(x - mx) for x in v))
    return [x - lse for x in v]


def teacher(model, seq, llama_logits):
    state = model.new_state()
    diffs = []
    for pos, tok in enumerate(seq):
        logits = fx.step(model, tok, state)
        diffs.append(max(abs(a - b) for a, b in
                         zip(logprobs(logits),
                             logprobs(llama_logits[pos]))))
    return diffs


def parse_dump(text):
    dump, pos = {}, None
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "===":
            pos = int(p[2])
            dump[pos] = []
        elif p[0] == "TENSOR" and "contig=1" in line:
            idx = [i for i, t in enumerate(p) if t.startswith("ne=")][0]
            dump[pos].append((" ".join(p[1:idx]),
                              [float(x) for x in p[idx + 2:]]))
        elif p[0] == "LOGITS":
            dump[pos].append(("LOGITS", [float(x) for x in p[1:]]))
    return dump


def get(dump, pos, name, occ=0):
    hits = [v for n, v in dump[pos] if n == name]
    return hits[occ] if occ < len(hits) else None


def delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def llama_greedy(gguf, port):
    proc = subprocess.Popen(
        [os.path.join(LLAMA_DIR, "llama-server"), "-m", gguf,
         "--port", str(port), "-t", "1", "-tb", "1", "--no-warmup",
         "-ub", "1", "-fa", "off", "-ctk", "f32", "-ctv", "f32"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        cwd=LLAMA_DIR)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited")
                time.sleep(0.5)
        out = []
        for prompt in PROMPTS:
            body = json.dumps({
                "prompt": prompt, "n_predict": 16, "temperature": 0,
                "ignore_eos": True, "return_tokens": True,
                "cache_prompt": False}).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/completion", data=body,
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                out.append(json.load(resp)["tokens"])
        return out
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def main():
    mod, model, data, tensors = fx.dequantized_model()
    print(f"fixture {len(data)} bytes (s727 gate fixture, synthetic)")
    if not os.path.isfile(os.path.join(LLAMA_DIR, "llama-server")):
        print(f"NOTE llama-server not found at {LLAMA_DIR}; "
              "restore per docs/LLAMA-RESTORE.md to run this gate")
        return 0
    td = tempfile.mkdtemp(prefix="s736-", dir=REPO)
    try:
        ts = []
        for t in tensors:
            blob = fx.quantize(t["type"], t["flat"])
            nt = dict(t)
            nt["flat"] = fx.dequantize(t["type"], blob, len(t["flat"]))
            nt["type"] = fx.F32
            ts.append(nt)
        gguf = os.path.join(td, "allf32.gguf")
        with open(gguf, "wb") as f:
            f.write(fx.build_gguf(model, ts))

        # per-tensor dump, prompt1 first two tokens
        dump_bin = os.path.join(td, "dump")
        subprocess.run(
            ["g++", "-O2", "-std=c++17",
             f"-I{LLAMA_SRC}/include", f"-I{LLAMA_SRC}/ggml/include",
             os.path.join(HERE, "dump.cpp"),
             f"-L{LLAMA_DIR}", "-lllama", "-lggml", "-lggml-base",
             f"-Wl,-rpath,{LLAMA_DIR}", "-o", dump_bin],
            check=True, capture_output=True,
            env=dict(os.environ, TMPDIR=td))
        seq = PROMPTS[0] + fx.reference_run(model, PROMPTS[0], 16)[
            "generated"][:7]
        out = subprocess.run([dump_bin, gguf] + [str(t) for t in seq],
                             check=True, capture_output=True, text=True,
                             cwd=LLAMA_DIR).stdout
        dump = parse_dump(out)
        llama_logits = [get(dump, p, "LOGITS") for p in range(len(seq))]

        # first-divergence evidence at pos1 (layer 3 = only full attn):
        # inputs exact, Qcur/Kcur/indexer_q were the divergence pre-fix.
        L, d, c = model.layers[3], model.c["head_dim"], model.c
        state = model.new_state()
        for tok in PROMPTS[0][:2]:
            fx.step(model, tok, state)
        # recompute layer-3 normed q/k from llama's own Qcur_full/Kcur
        # is unnecessary: s115 hc_mixed-3 matched llama to <1e-5 in
        # the investigation; here assert roped outputs match llama
        # when s115 rope (NEOX) is applied to llama Qcur_normed.
        for name, normed_name, occ in [("Qcur-3", "Qcur_normed-3", 0),
                                       ("Kcur-3", "Kcur_normed-3", 1)]:
            normed = get(dump, 1, normed_name)
            heads = len(normed) // d
            roped = [v for h in range(heads)
                     for v in mod.rope(normed[h * d:(h + 1) * d], 1, c)]
            dd = delta(roped, get(dump, 1, name, occ))
            print(f"pos1 {name}: NEOX rope(llama {normed_name}) "
                  f"max|d|={dd:.3g}")
            check(f"pos1 {name} is NEOX-paired RoPE", dd < 1e-5,
                  f"max|d|={dd:.3g}")
            roped_old = [v for h in range(heads) for v in
                         rope_interleaved(normed[h * d:(h + 1) * d], 1, c)]
            dd_old = delta(roped_old, get(dump, 1, name, occ))
            print(f"pos1 {name}: interleaved rope max|d|={dd_old:.3g} "
                  "(pre-s736 s115, the divergence)")
            check(f"pos1 {name} interleaved pairing diverges",
                  dd_old > 0.1, f"max|d|={dd_old:.3g}")

        # teacher-forced logits, fixed vs pre-fix pairing
        diffs = teacher(model, seq, llama_logits)
        print("teacher max|dlogprob| pos0..10 (NEOX fix): "
              f"{[round(x, 6) for x in diffs]}")
        check("teacher diff < 1e-3 at every pos0..10",
              max(diffs) < 1e-3, f"max={max(diffs):.6f}")
        saved = mod.rope
        mod.rope = rope_interleaved
        try:
            old = teacher(model, seq, llama_logits)
        finally:
            mod.rope = saved
        print("teacher max|dlogprob| pos0..10 (interleaved, pre-fix): "
              f"{[round(x, 6) for x in old]}")
        check("pre-fix reproduction: pos0 < 1e-3, pos1 in [0.10,0.20]",
              old[0] < 1e-3 and 0.10 <= old[1] <= 0.20,
              f"pos0={old[0]:.6f} pos1={old[1]:.6f}")

        # greedy agreement all-F32, both prompts
        got = llama_greedy(gguf, 18171)
        ref = [fx.reference_run(model, p, 16)["generated"]
               for p in PROMPTS]
        print(f"llama all-F32 greedy: {got}")
        print(f"s115 (NEOX) greedy:   {ref}")
        check("greedy 16/16 both prompts vs llama all-F32",
              got == ref, f"llama={got} ref={ref}")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    if FAILURES:
        print(f"check FAILED: {FAILURES}")
        return 1
    print("check ok: s736 root cause + fix verified (synthetic only)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
