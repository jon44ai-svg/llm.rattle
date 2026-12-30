#!/usr/bin/env python3
"""s733 gate: QSA selection semantics, s115 vs llama.cpp b13368.

Synthetic only (s727 gate fixture, seed 115). Rebuilds the fixture
in a temp dir, runs prebuilt llama-server b13368 under execution
flag variants, and sweeps single-change semantic variants of s115
qsa_selection in f64. Metric: greedy agreement /16 per prompt vs
llama default and vs s115 reference. See README.md hypotheses.

Run: python3 -I qsa-qwen4-s733/check.py
"""
import copy
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from operator import mul

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "qwen4-synth-gate"))
import fixture as fx  # noqa: E402

LLAMA_DIR = os.path.expanduser(
    "~/workspace/tools/llama.cpp-prebuilt/llama-b13368")
PROMPTS = [[2, 10, 20, 30], [2, 7, 99, 5, 64, 1]]
GEN = 16
FAILURES = []


def check(label, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {label}"
          + (f": {detail}" if detail else ""))
    if not ok:
        FAILURES.append(label)
    return ok


def agree(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# ---- llama-server runs ------------------------------------------------------
def llama_greedy(gguf, extra_args, port):
    proc = subprocess.Popen(
        [os.path.join(LLAMA_DIR, "llama-server"), "-m", gguf,
         "--port", str(port), "-t", "1", "-tb", "1", "--no-warmup"]
        + extra_args,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{port}/health", timeout=2)
                break
            except Exception:  # noqa: BLE001
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited {proc.returncode} args={extra_args}")
                time.sleep(0.5)
        out = []
        for prompt in PROMPTS:
            body = json.dumps({
                "prompt": prompt, "n_predict": GEN, "temperature": 0,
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
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---- s115 semantic variants -------------------------------------------------
def make_selection(mod, model, variant, log=None):
    """Parameterized qsa_selection; variant={} is s115 baseline."""
    c = model.c
    ratio = c["compress_ratio"]
    idim = c["indexer_dim"]

    def rope_rd(x, pos, rd, neox=False):
        out = list(x)
        if neox:
            half = rd // 2
            for i in range(half):
                ang = pos * c["rope_base"] ** (-2.0 * i / rd)
                ca, sa = math.cos(ang), math.sin(ang)
                a, b = x[i], x[i + half]
                out[i] = a * ca - b * sa
                out[i + half] = a * sa + b * ca
            return out
        for i in range(rd // 2):
            ang = pos * c["rope_base"] ** (-2.0 * i / rd)
            ca, sa = math.cos(ang), math.sin(ang)
            a, b = x[2 * i], x[2 * i + 1]
            out[2 * i] = a * ca - b * sa
            out[2 * i + 1] = a * sa + b * ca
        return out

    def sel(x, L, st, pos):
        v = variant
        n_ctx = pos + 1
        offset = 1 if v.get("align_offset1") else 0
        body = n_ctx - offset
        if v.get("vis_lag") or v.get("vis_lag_drop"):
            n_blocks = pos // ratio if not offset else (pos - offset) // ratio
        else:
            n_blocks = body // ratio
        tail_start = offset + n_blocks * ratio
        tail = list(range(tail_start, n_ctx))
        if v.get("vis_lag_drop"):
            tail = list(range(offset + (body // ratio) * ratio, n_ctx))
        if v.get("tail_excluded"):
            tail = []
        always = list(range(offset)) if offset else []
        if n_blocks == 0:
            return sorted(always + tail) or [pos]
        q_raw = mod.matvec(L["idx_q"], x)
        qn = L["idx_k_norm"] if v.get("norm_swap") else L["idx_q_norm"]
        kn = L["idx_q_norm"] if v.get("norm_swap") else L["idx_k_norm"]
        rd = idim if v.get("rope_full_dim") else c["rope_dim"]
        q = []
        for h in range(c["indexer_heads"]):
            seg = q_raw[h * idim:(h + 1) * idim]
            if v.get("no_q_norm") or v.get("no_norms"):
                seg = list(seg)
            elif v.get("norm_after_rope"):
                seg = mod.rmsnorm(rope_rd(seg, pos, rd, v.get("rope_neox")), qn)
                q.append(seg)
                continue
            else:
                seg = mod.rmsnorm(seg, qn)
            if not v.get("rope_none_q") and not v.get("rope_none_both"):
                seg = rope_rd(seg, pos, rd, v.get("rope_neox"))
            q.append(seg)
        scores = []
        for b in range(n_blocks):
            members = [st["idx_raw"][offset + b * ratio + m]
                       for m in range(ratio)]
            if v.get("pooled_mean_normed"):
                pooled = [sum(mod.rmsnorm(mk, kn)[i] for mk in members)
                          / ratio for i in range(idim)]
            elif v.get("pooled_mean_roped"):
                parts = [rope_rd(mod.rmsnorm(mk, kn),
                                 offset + b * ratio + m, rd,
                                 v.get("rope_neox"))
                         for m, mk in enumerate(members)]
                pooled = [sum(p[i] for p in parts) / ratio
                          for i in range(idim)]
                scores.append(score_of(v, q, pooled, idim))
                continue
            else:
                agg = [sum(mk[i] for mk in members) for i in range(idim)]
                if not v.get("pooled_sum"):
                    agg = [a / ratio for a in agg]
                if v.get("no_k_norm") or v.get("no_norms"):
                    pooled = agg
                elif v.get("norm_after_rope"):
                    pooled = agg  # norm applied after rope below
                else:
                    pooled = mod.rmsnorm(agg, kn)
            ppos = offset + b * ratio
            if v.get("pooled_pos_last"):
                ppos += ratio - 1
            elif v.get("pooled_pos_mid"):
                ppos += (ratio - 1) / 2.0
            elif v.get("pooled_pos_blockidx"):
                ppos = b
            if not v.get("rope_none_pooled") and not v.get("rope_none_both"):
                pooled = rope_rd(pooled, ppos, rd, v.get("rope_neox"))
            if v.get("norm_after_rope") and not v.get("no_k_norm"):
                pooled = mod.rmsnorm(pooled, kn)
            scores.append(score_of(v, q, pooled, idim))
        if v.get("budget_blocks_topk"):
            n_top = min(n_blocks, c["indexer_top_k"])
        elif v.get("tail_in_budget"):
            n_top = min(n_blocks,
                        max(0, (c["indexer_top_k"] - len(tail)) // ratio))
        else:
            n_top = min(n_blocks, c["indexer_top_k"] // ratio)
        if v.get("tie_flip"):
            top = sorted(range(n_blocks),
                         key=lambda b: (-scores[b], -b))[:n_top]
        elif v.get("keep_oldest"):
            top = list(range(n_top))
        elif v.get("keep_newest"):
            top = list(range(n_blocks - n_top, n_blocks))
        else:
            top = sorted(range(n_blocks),
                         key=lambda b: (-scores[b], b))[:n_top]
        cells = sorted(always
                       + [offset + b * ratio + m for b in top
                          for m in range(ratio)] + tail)
        if not cells:
            cells = [pos]
        if log is not None:
            ranked = sorted(scores, reverse=True)
            gap = (ranked[n_top - 1] - ranked[n_top]
                   if 0 < n_top < n_blocks else None)
            log.append(dict(pos=pos, n_blocks=n_blocks, top=sorted(top),
                            tail=tail, scores=[round(s, 6) for s in scores],
                            cut_gap=gap, cells=cells))
        return cells

    return sel


def score_of(v, q, pooled, idim):
    dots = [sum(map(mul, qh, pooled)) for qh in q]
    if v.get("no_relu"):
        s = sum(dots)
    elif v.get("relu_after_sum"):
        s = max(sum(dots), 0.0)
    elif v.get("score_max_head"):
        s = max(max(d, 0.0) for d in dots)
    else:
        s = sum(max(d, 0.0) for d in dots)
    if not v.get("scale_none"):
        s /= math.sqrt(idim)
    return s


VARIANTS = [
    ("baseline", {}),
    ("tie_flip", {"tie_flip": 1}),
    ("scale_none", {"scale_none": 1}),
    ("pooled_pos_last", {"pooled_pos_last": 1}),
    ("pooled_pos_mid", {"pooled_pos_mid": 1}),
    ("pooled_pos_blockidx", {"pooled_pos_blockidx": 1}),
    ("vis_lag_tail", {"vis_lag": 1}),
    ("vis_lag_drop", {"vis_lag_drop": 1}),
    ("tail_excluded", {"tail_excluded": 1}),
    ("tail_in_budget", {"tail_in_budget": 1}),
    ("budget_blocks_topk", {"budget_blocks_topk": 1}),
    ("align_offset1", {"align_offset1": 1}),
    ("pooled_mean_normed", {"pooled_mean_normed": 1}),
    ("pooled_mean_roped", {"pooled_mean_roped": 1}),
    ("pooled_sum", {"pooled_sum": 1}),
    ("norm_swap", {"norm_swap": 1}),
    ("no_q_norm", {"no_q_norm": 1}),
    ("no_k_norm", {"no_k_norm": 1}),
    ("no_norms", {"no_norms": 1}),
    ("norm_after_rope", {"norm_after_rope": 1}),
    ("no_relu", {"no_relu": 1}),
    ("relu_after_sum", {"relu_after_sum": 1}),
    ("score_max_head", {"score_max_head": 1}),
    ("rope_full_dim", {"rope_full_dim": 1}),
    ("rope_neox", {"rope_neox": 1}),
    ("rope_none_pooled", {"rope_none_pooled": 1}),
    ("rope_none_q", {"rope_none_q": 1}),
    ("rope_none_both", {"rope_none_both": 1}),
    ("keep_oldest", {"keep_oldest": 1}),
    ("keep_newest", {"keep_newest": 1}),
]


def variant_greedy(mod, model, variant, log=None):
    model.qsa_selection = make_selection(mod, model, variant, log)
    try:
        return [fx.reference_run(model, p, GEN)["generated"]
                for p in PROMPTS]
    finally:
        del model.qsa_selection


# ---- teacher-forced logits + fixture type/metadata variants -----------------
def serve(gguf, port, extra=()):
    proc = subprocess.Popen(
        [os.path.join(LLAMA_DIR, "llama-server"), "-m", gguf,
         "--port", str(port), "-t", "1", "-tb", "1", "--no-warmup"]
        + list(extra),
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health",
                                   timeout=2)
            return proc
        except Exception:  # noqa: BLE001
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited {proc.returncode}")
            time.sleep(0.5)
    raise RuntimeError("llama-server health timeout")


def completion(port, body):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.load(resp)


def llama_greedy_port(port):
    return [completion(port, {
        "prompt": prompt, "n_predict": GEN, "temperature": 0,
        "ignore_eos": True, "return_tokens": True,
        "cache_prompt": False})["tokens"] for prompt in PROMPTS]


def teacher_diffs(port, model, seq, positions, ple_off=False,
                  topk=None, ratio=None):
    """max|dlogprob| llama vs s115 f64, teacher-forced along seq."""
    out = []
    for pos in positions:
        d = completion(port, {
            "prompt": seq[:pos + 1], "n_predict": 1, "temperature": 0,
            "ignore_eos": True, "return_tokens": True,
            "cache_prompt": False, "n_probs": 128})
        ll = [None] * 128
        for e in d["completion_probabilities"][0]["top_logprobs"]:
            ll[e["id"]] = e["logprob"]
        saved = (model.c["ple_layer"], model.c["indexer_top_k"],
                 model.c["compress_ratio"])
        if ple_off:
            model.c["ple_layer"] = -1
        if topk is not None:
            model.c["indexer_top_k"] = topk
        if ratio is not None:
            model.c["compress_ratio"] = ratio
        try:
            state = model.new_state()
            for tok in seq[:pos + 1]:
                logits = fx.step(model, tok, state)
        finally:
            (model.c["ple_layer"], model.c["indexer_top_k"],
             model.c["compress_ratio"]) = saved
        mx = max(logits)
        lse = mx + math.log(sum(math.exp(v - mx) for v in logits))
        out.append(max(abs((logits[i] - lse) - ll[i])
                       for i in range(128)))
    return out


def build_variant(model, tensors, path, convert=lambda t: False,
                  md_fn=None, drop=lambda t: False):
    """GGUF with dequantized values; convert(t)->True retypes to F32
    (same values, so only ggml execution numerics change)."""
    ts = []
    for t in tensors:
        if drop(t):
            continue
        blob = fx.quantize(t["type"], t["flat"])
        nt = dict(t)
        nt["flat"] = fx.dequantize(t["type"], blob, len(t["flat"]))
        if convert(t):
            nt["type"] = fx.F32
        ts.append(nt)
    if md_fn is None:
        data = fx.build_gguf(model, ts)
    else:
        orig = fx.metadata
        fx.metadata = lambda m: md_fn(orig(m))
        try:
            data = fx.build_gguf(model, ts)
        finally:
            fx.metadata = orig
    with open(path, "wb") as f:
        f.write(data)


def set_md(md, key, val):
    return [(k, val if k == key else v) for k, v in md]


def main():
    mod, model, data, tensors = fx.dequantized_model()
    print(f"fixture {len(data)} bytes (s727 gate fixture, synthetic)")
    ref = variant_greedy(mod, model, {})
    print(f"s115 reference greedy: {ref}")

    # selection diagnostics along reference trajectory (H2/H5)
    for pi, prompt in enumerate(PROMPTS):
        log = []
        model.qsa_selection = make_selection(mod, model, {}, log)
        try:
            fx.reference_run(model, prompt, GEN)
        finally:
            del model.qsa_selection
        binding = [e for e in log if e["cut_gap"] is not None]
        print(f"prompt{pi + 1} binding positions "
              f"{[e['pos'] for e in binding]}")
        for e in binding[:4]:
            print(f"  pos{e['pos']} blocks={e['n_blocks']} "
                  f"top={e['top']} tail={e['tail']} "
                  f"scores={e['scores']} cut_gap={e['cut_gap']:.6f}")
        zero_ties = [e["pos"] for e in binding if e["cut_gap"] == 0.0]
        print(f"  exact-zero cut ties at pos {zero_ties} "
              "(ReLU-dead blocks score exactly 0)")

    if not os.path.isfile(os.path.join(LLAMA_DIR, "llama-server")):
        print(f"NOTE llama-server not found at {LLAMA_DIR}; "
              "variant sweep vs reference only")
        target = None
    else:
        target = llama_sections(model, tensors, data, ref)

    # semantic variant sweep (H2/H4)
    print("variant sweep (agree vs llama-default / vs ref, per prompt):")
    winners = []
    for name, variant in VARIANTS:
        got = variant_greedy(mod, model, variant)
        vs_llama = ([agree(g, t) for g, t in zip(got, target)]
                    if target else None)
        vs_ref = [agree(g, r) for g, r in zip(got, ref)]
        exact = target is not None and got == target
        if exact:
            winners.append(name)
        print(f"  {name:22s} vs_llama={vs_llama} vs_ref={vs_ref}"
              + ("  == LLAMA EXACT" if exact else ""))
    print(f"exact-llama variants: {winners}")
    check("no single-change QSA semantic variant reproduces llama",
          winners == [], f"winners={winners}")

    if FAILURES:
        print(f"check FAILED: {FAILURES}")
        return 1
    print("check ok: s733 investigation gate ran "
          "(verdict in README; synthetic only)")
    return 0


def llama_sections(model, tensors, data, ref):
    seq = PROMPTS[0] + ref[0]
    with tempfile.TemporaryDirectory() as td:
        base = os.path.join(td, "fixture.gguf")
        with open(base, "wb") as f:
            f.write(data)

        # H1/H3: flag variants on the original fixture
        flag_sets = [
            ("default", []),
            ("fa_off", ["-fa", "off"]),
            ("kv_f32", ["-ctk", "f32", "-ctv", "f32"]),
            ("fa_off+kv_f32", ["-fa", "off", "-ctk", "f32",
                               "-ctv", "f32"]),
            ("ubatch1", ["-ub", "1"]),
            ("ubatch1+fa_off+kv_f32",
             ["-ub", "1", "-fa", "off", "-ctk", "f32", "-ctv", "f32"]),
        ]
        target = None
        for i, (name, args) in enumerate(flag_sets):
            proc = serve(base, 18131 + i, args)
            try:
                got = llama_greedy_port(18131 + i)
            finally:
                proc.terminate(); proc.wait(timeout=10)
            if name == "default":
                target = got
            print(f"llama[{name}] greedy={got} agree_vs_ref="
                  f"{[agree(g, r) for g, r in zip(got, ref)]}/16")
        check("H1 reproduction 7/16+6/16",
              [agree(g, r) for g, r in zip(target, ref)] == [7, 6],
              f"llama={target}")

        # teacher-forced: is the dense regime actually exact?
        proc = serve(base, 18141,
                     ["-ub", "1", "-fa", "off", "-ctk", "f32",
                      "-ctv", "f32"])
        try:
            diffs = teacher_diffs(18141, model, seq, range(11))
        finally:
            proc.terminate(); proc.wait(timeout=10)
        print("teacher max|dlogprob| by pos (orig fixture, "
              f"fa_off+kv_f32+ub1): {[round(d, 5) for d in diffs]}")
        check("dense-regime logits NOT exact (pos3 diff > 0.05)",
              diffs[3] > 0.05, f"pos3={diffs[3]:.5f}")

        # type conversion: same dequantized values, F32 execution
        exact = ["-ub", "1", "-fa", "off", "-ctk", "f32", "-ctv", "f32"]
        for j, (name, conv) in enumerate([
                ("all-F32", lambda t: True),
                ("Q8_0->F32 only", lambda t: t["type"] == fx.Q8_0),
                ("BF16->F32 only", lambda t: t["type"] == fx.BF16)]):
            path = os.path.join(td, f"v{j}.gguf")
            build_variant(model, tensors, path, convert=conv)
            proc = serve(path, 18151 + j, exact)
            try:
                got = llama_greedy_port(18151 + j)
                diffs = teacher_diffs(18151 + j, model, seq,
                                      [0, 1, 3, 9, 10])
            finally:
                proc.terminate(); proc.wait(timeout=10)
            print(f"llama[{name}] greedy agree_vs_ref="
                  f"{[agree(g, r) for g, r in zip(got, ref)]}/16 "
                  f"teacher pos[0,1,3,9,10] max|dlogprob|="
                  f"{[round(d, 5) for d in diffs]}")
            if name == "all-F32":
                check("all-F32 prompt2 greedy exact 16/16 "
                      "(QSA binding, selection matches)",
                      agree(got[1], ref[1]) == 16, f"got={got[1]}")
                check("all-F32 pos0 teacher exact (<1e-3)",
                      diffs[0] < 1e-3, f"pos0={diffs[0]:.6f}")

        # ablations on all-F32: QSA off / PLE off, diff persists?
        abl = [
            ("allF32 topk1024", dict(
                md_fn=lambda md: set_md(
                    md, "qwen4exp.attention.indexer.top_k", 1024)),
             dict(topk=1024)),
            ("allF32 compress0", dict(
                md_fn=lambda md: set_md(
                    md, "qwen4exp.attention.compress_ratios",
                    [0, 0, 0, 0])),
             dict(ratio=0)),
            ("allF32 no-PLE", dict(
                md_fn=lambda md: [(k, v) for k, v in md
                                  if ".ple." not in k
                                  and "per_layer" not in k],
                drop=lambda t: "ple" in t["name"]
                or "per_layer" in t["name"]),
             dict(ple_off=True)),
        ]
        for j, (name, build_kw, teach_kw) in enumerate(abl):
            path = os.path.join(td, f"a{j}.gguf")
            build_variant(model, tensors, path,
                          convert=lambda t: True, **build_kw)
            proc = serve(path, 18161 + j, exact)
            try:
                diffs = teacher_diffs(18161 + j, model, seq,
                                      range(11), **teach_kw)
            finally:
                proc.terminate(); proc.wait(timeout=10)
            print(f"teacher {name} max|dlogprob| by pos: "
                  f"{[round(d, 5) for d in diffs]}")
    return target


if __name__ == "__main__":
    sys.exit(main())
