#!/usr/bin/env python3
"""s715 quality parity vs ggml [VM t1]: KL(ggml-default ||
ours) for shipped / candidate / shipped-exact, s685
shape (alice pos16..47, llama-b13368 -t 1 default).
Ours logits from /tmp/s715-kl/{shipped,candidate,exact}.log
(kl_check.py dump + --attn exact run). ggml logprobs
cached /tmp/s715-kl/ggml_default.npz.
"""
import ast
import json
import os
import pathlib
import subprocess
import time
import urllib.request

import numpy as np

ROOT = pathlib.Path(__file__).parent.parent
MODEL = os.path.expanduser(
    "~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
LL = os.path.expanduser(
    "~/workspace/llm-test-vm/llama-b13368/llama-b13368")
POS = list(range(16, 48))
IDS = ast.literal_eval(
    (ROOT / "archive/quality-kl/ggml_ids.txt").read_text())


def ours(name):
    logits, vocab = {}, None
    for line in open(f"/tmp/s715-kl/{name}.log"):
        if line.startswith("klpos "):
            kv = dict(x.split("=")
                      for x in line.split()[1:])
            vocab = int(kv["vocab"])
        elif line.startswith("L "):
            p = line.split()
            pos, base = int(p[1]), int(p[2])
            if pos in POS:
                logits.setdefault(pos, np.empty(vocab))
                v = np.array(p[3:], dtype=np.float64)
                logits[pos][base:base + len(v)] = v
    assert sorted(logits) == POS
    lp = {}
    for pos in POS:
        x = logits[pos]
        m = x.max()
        lp[pos] = x - (m + np.log(np.exp(x - m).sum()))
    return lp


def ggml():
    cache = pathlib.Path("/tmp/s715-kl/ggml_default.npz")
    if cache.exists():
        z = np.load(cache)
        return {int(k): z[k] for k in z.files}
    srv = subprocess.Popen(
        ["taskset", "-c", "3", f"{LL}/llama-server",
         "-m", MODEL, "-c", "512", "-t", "1",
         "--port", "18215", "--host", "127.0.0.1"],
        stdout=open("/tmp/s715-kl/server.log", "w"),
        stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                if b'"status":"ok"' in urllib.request.urlopen(
                        "http://127.0.0.1:18215/health",
                        timeout=2).read():
                    break
            except Exception:
                time.sleep(1)
        lp = {}
        for pos in POS:
            body = json.dumps(
                {"prompt": IDS[:pos + 1], "n_predict": 1,
                 "n_probs": 151936, "temperature": 0,
                 "cache_prompt": False}).encode()
            req = urllib.request.Request(
                "http://127.0.0.1:18215/completion", body,
                {"Content-Type": "application/json"})
            resp = json.load(
                urllib.request.urlopen(req, timeout=600))
            tl = resp["completion_probabilities"][0][
                "top_logprobs"]
            assert len(tl) == 151936
            arr = np.empty(151936)
            for e in tl:
                arr[e["id"]] = e["logprob"]
            lp[pos] = arr
            print("ggml", pos, flush=True)
        np.savez_compressed(
            cache, **{str(k): v for k, v in lp.items()})
        return lp
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=10)
        except Exception:
            srv.kill()


def main():
    print("loadavg", os.getloadavg(), flush=True)
    g = ggml()
    for name in ["shipped", "candidate", "exact"]:
        o = ours(name)
        kls, flips, top20 = [], 0, []
        for pos in POS:
            p = np.exp(g[pos])
            kls.append(float((p * (g[pos] - o[pos])).sum()))
            flips += int(np.argmax(g[pos])
                         != np.argmax(o[pos]))
            gt = set(np.argsort(g[pos])[-20:].tolist())
            ot = set(np.argsort(o[pos])[-20:].tolist())
            top20.append(len(gt & ot))
        print(f"KL(ggml-default||{name}) mean="
              f"{np.mean(kls):.4f} max={np.max(kls):.4f} "
              f"flips={flips}/32 top20={np.mean(top20):.2f}",
              flush=True)


if __name__ == "__main__":
    main()
