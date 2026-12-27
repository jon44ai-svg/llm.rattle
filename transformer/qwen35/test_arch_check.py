#!/usr/bin/env python3
"""Gate for s105: arch_check rules on synthetic qwen3 / qwen35 GGUFs.
Run: python3 -I transformer/qwen35/test_arch_check.py (needs numpy + gguf)."""
from __future__ import annotations

import os
import sys
import tempfile

import gguf
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, "loader", "gguf")]
import arch_check as A  # noqa: E402
import gguf_ref as G  # noqa: E402

T = np.zeros(32, np.float32)


def write(path, arch, n_layer, interval=None, recurrent=None, drop=()):
    w = gguf.GGUFWriter(path, arch)
    w.add_block_count(n_layer)
    if arch == "qwen35":
        for k, v in (("ssm.conv_kernel", 4), ("ssm.inner_size", 4096), ("ssm.state_size", 128),
                     ("ssm.time_step_rank", 32), ("ssm.group_count", 16)):
            if k not in drop:
                w.add_uint32(f"{arch}.{k}", v)
        w.add_array(f"{arch}.rope.dimension_sections", [11, 11, 10, 0])
        if interval is not None:
            w.add_uint32(f"{arch}.full_attention_interval", interval)
        if recurrent is not None:
            w.add_array(f"{arch}.attention.recurrent_layers", [bool(x) for x in recurrent])
    kinds = A.layer_kinds({"general.architecture": arch, f"{arch}.block_count": n_layer,
                           **({f"{arch}.full_attention_interval": interval} if interval else {}),
                           **({f"{arch}.attention.recurrent_layers": recurrent} if recurrent else {})})
    for i, kind in enumerate(kinds):
        p = f"blk.{i}."
        names = ["attn_norm.weight", "ffn_norm.weight" if arch == "qwen3" else "attn_post_norm.weight"]
        names += (["attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight"] if kind == "full"
                  else list(A.LINEAR_TENSORS))
        for n in names:
            if p + n not in drop:
                w.add_tensor(p + n, T)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return G.parse_file(path)


def main():
    # llama.cpp rule: linear iff (i+1) % interval != 0
    k = A.layer_kinds({"general.architecture": "qwen35", "qwen35.block_count": 24})
    assert k.count("full") == 6 and [i for i, x in enumerate(k) if x == "full"] == [3, 7, 11, 15, 19, 23]
    with tempfile.TemporaryDirectory() as td:
        r = A.check(write(os.path.join(td, "q3.gguf"), "qwen3", 28))
        assert r == {"arch": "qwen3", "layers": 28, "linear": 0, "full": 28, "problems": [], "engine_needs": []}, r
        r = A.check(write(os.path.join(td, "q35.gguf"), "qwen35", 24, interval=4))
        assert (r["linear"], r["full"], r["problems"]) == (18, 6, []) and len(r["engine_needs"]) == 5, r
        rec = [1, 1, 0, 1, 1, 0, 1, 1]
        r = A.check(write(os.path.join(td, "q35r.gguf"), "qwen35", 8, recurrent=rec))
        assert (r["linear"], r["full"], r["problems"]) == (6, 2, []), r
        r = A.check(write(os.path.join(td, "bad.gguf"), "qwen35", 8, interval=4,
                          drop=("ssm.state_size", "blk.0.ssm_out.weight", "blk.3.attn_q_norm.weight")))
        assert sorted(r["problems"]) == sorted(["missing key qwen35.ssm.state_size", "missing blk.0.ssm_out.weight",
                                                "missing blk.3.attn_q_norm.weight"]), r
    print("s105 arch_check: qwen3 28 full; qwen35 24 -> 18 linear + 6 full (layers 3,7,...,23); "
          "explicit recurrent_layers honoured; 3 injected omissions all reported")


if __name__ == "__main__":
    main()
