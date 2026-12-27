#!/usr/bin/env python3
"""Classify a Qwen3 / Qwen3.5 GGUF and list what our engine is missing (s105).

Rules mirror llama.cpp src/models/qwen35.cpp (commit a7309679) as summarised
in DIFF.md. Input is a parsed GGUF (loader/gguf/gguf_ref.py), so it runs on
metadata and tensor names only, never on weights.
"""
from __future__ import annotations

QWEN35_KEYS = ("ssm.conv_kernel", "ssm.inner_size", "ssm.state_size",
               "ssm.time_step_rank", "ssm.group_count", "rope.dimension_sections")
QWEN4_KEYS = ("hyper_connection.count", "attention.indexer.head_count", "attention.indexer.key_length",
              "attention.indexer.top_k", "expert_count", "expert_used_count")
MOE_TENSORS = ("ffn_gate_inp.weight", "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight")
LINEAR_TENSORS = ("ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight")


def layer_kinds(meta: dict) -> list[str]:
    arch = meta["general.architecture"]
    n = int(meta[f"{arch}.block_count"])
    if arch == "qwen3":
        return ["full"] * n
    if arch not in ("qwen35", "qwen4exp"):
        raise ValueError(f"unsupported architecture {arch!r}")
    rec = meta.get(f"{arch}.attention.recurrent_layers")
    if rec is not None:
        assert len(rec) >= n
        return ["linear" if rec[i] else "full" for i in range(n)]
    interval = int(meta.get(f"{arch}.full_attention_interval", 4))
    if interval == 0:
        raise ValueError("full_attention_interval must be non-zero")
    return ["linear" if (i + 1) % interval != 0 else "full" for i in range(n)]


def check(gf) -> dict:
    meta = gf.metadata
    arch = meta["general.architecture"]
    names = {t.name for t in gf.tensors}
    kinds = layer_kinds(meta)
    problems, needs = [], []
    if arch in ("qwen35", "qwen4exp"):
        for k in QWEN35_KEYS + (QWEN4_KEYS if arch == "qwen4exp" else ()):
            if f"{arch}.{k}" not in meta:
                problems.append(f"missing key {arch}.{k}")
    for i, kind in enumerate(kinds):
        p = f"blk.{i}."
        if f"{p}attn_norm.weight" not in names:
            problems.append(f"missing {p}attn_norm.weight")
        if kind == "full":
            for t in ("attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight"):
                if p + t not in names:
                    problems.append(f"missing {p}{t}")
        else:
            for t in LINEAR_TENSORS:
                if p + t not in names:
                    problems.append(f"missing {p}{t}")
        ffn_norm = "ffn_norm.weight" if arch == "qwen3" else "attn_post_norm.weight"
        if arch == "qwen4exp":
            moe = int(meta.get(f"{arch}.expert_count", 0)) > 0
            for t in (MOE_TENSORS if moe else ("ffn_down.weight",)) + ("hc_attn_norm.weight", "hc_ffn_norm.weight"):
                if p + t not in names:
                    problems.append(f"missing {p}{t}")
            if kind == "full" and p + "indexer.q_proj.weight" not in names:
                problems.append(f"missing {p}indexer.q_proj.weight")
        elif p + ffn_norm not in names:
            problems.append(f"missing {p}{ffn_norm}")
    if arch in ("qwen35", "qwen4exp"):
        needs = ["gated-delta-net linear attention", "causal conv1d state", "interleaved partial M-RoPE",
                 "sigmoid output gate on full attention", "recurrent state cache"]
    if arch == "qwen4exp":
        needs += ["MoE softmax top-k routing + expert matvec", "sigmoid-gated shared expert",
                  "hyper-connection stream mixing", "indexer top-k sparse attention", "PLE n-gram embeddings"]
    return {"arch": arch, "layers": len(kinds), "linear": kinds.count("linear"),
            "full": kinds.count("full"), "problems": problems, "engine_needs": needs}
