#!/usr/bin/env python3
"""Tests for matvec.py (s37 s38 s39 s48 s49). Run: python3 -I kernels/ref/test_matvec.py"""
from __future__ import annotations

import os
import struct
import sys
import tempfile

import numpy as np
from gguf import GGMLQuantizationType as QT
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p in (HERE, os.path.join(ROOT, "kernels", "layout"), os.path.join(ROOT, "kernels", "q6k"), os.path.join(ROOT, "loader", "gguf")):
    sys.path.insert(0, p)
import matvec as MV  # noqa: E402
import q4k_layout as L4  # noqa: E402
import q6k_ref as R6  # noqa: E402

rng = np.random.default_rng(37)


def rand_blocks(n, nbytes, dpos, dscale=1e-2):
    b = rng.integers(0, 256, (n, nbytes), dtype=np.uint8)
    for p in dpos:  # realistic small positive/negative f16 scales
        b[:, p:p + 2] = (rng.uniform(-1, 1, n) * dscale).astype(np.float16).view(np.uint8).reshape(n, 2)
    return b


def oracle_rows(w: bytes, qt, rows):
    return dequantize(np.frombuffer(w, np.uint8), qt).reshape(rows, -1).astype(np.float64)


def test_unpack_vs_scalar():
    b4 = rand_blocks(64, 144, (0, 2))
    _, _, sc, m, q = MV.q4k_unpack(b4)
    for k in range(64):
        blk = b4[k].tobytes()
        assert [L4.scale_min(blk, j) for j in range(8)] == list(zip(sc[k].tolist(), m[k].tolist()))
        assert [L4.q4_at(blk, i) for i in range(256)] == q[k].tolist()
    b6 = rand_blocks(64, 210, (208,))
    _, _, u = MV.q6k_unpack(b6)
    for k in range(64):
        assert R6.unpack_block(b6[k].tobytes()) == u[k].tolist()
    # integer parts vs scalar references
    for k in range(64):
        qv = rng.integers(-127, 128, 256)
        assert MV.q6k_block_ints(b6[k:k + 1], qv[None].astype(np.int8))[0] == R6.block_t_direct(b6[k].tobytes(), qv.tolist())
        S, M = MV.q4k_block_ints(b4[k:k + 1], qv[None].astype(np.int8))
        assert (S[0], M[0]) == L4.block_ints(b4[k].tobytes(), qv.tolist())
    print("unpack + block ints: 64 Q4_K and 64 Q6_K blocks match scalar references")


def test_q8k():
    x = (rng.standard_normal(4096) * rng.uniform(0.1, 10)).astype(np.float32)
    x[:256] = 0.0  # all-zero block
    d, q, bs = MV.quantize_q8k(x)
    assert d[0] == 0 and not q[0].any()
    assert q.min() >= -127 and q.max() <= 127
    assert np.array_equal(bs, q.reshape(-1, 16, 16).astype(np.int32).sum(2))
    err = np.abs(MV.dequant_q8k(d, q) - x.astype(np.float64)).reshape(-1, 256).max(1)
    assert np.all(err <= d.astype(np.float64) * 0.5 * (1 + 1e-6))
    print("Q8_K: range, bsums, |x - dq(x)| <= d/2 on 16 blocks")


def dot_check(qt, bb, dpos, rows, cols, tiles=(1, 4)):
    w = rand_blocks(rows * cols // 256, bb, dpos).tobytes()
    x = rng.standard_normal(cols).astype(np.float32)
    name = "Q4_K" if qt == QT.Q4_K else "Q6_K"
    ys = [MV.matvec(w, rows, cols, name, x, row_tile=t) for t in tiles]
    for y in ys[1:]:
        assert np.array_equal(ys[0].view(np.uint32), y.view(np.uint32)), "row_tile changed result"
    W = oracle_rows(w, qt, rows)
    d, q, _ = MV.quantize_q8k(x)
    ref_q = W @ MV.dequant_q8k(d, q)           # same activation quantization -> tight
    ref_f = W @ x.astype(np.float64)           # unquantized activation -> loose
    scale = np.abs(W) @ np.abs(x.astype(np.float64)) + 1e-30
    e_q = float(np.max(np.abs(ys[0] - ref_q) / scale))
    e_f = float(np.max(np.abs(ys[0] - ref_f) / scale))
    assert e_q < 1e-6, e_q
    assert e_f < 1e-2, e_f
    return name, e_q, e_f


def test_matvec():
    out = []
    # s37: single rows of each Qwen3 in-dim
    for cols in (1024, 2048, 3072, 6144):
        out.append(("Q4_K row", cols) + dot_check(QT.Q4_K, 144, (0, 2), 1, cols)[1:])
    # s38: Q4_K full matrices (attn_q 0.6B, attn_k 0.6B, ffn_down 0.6B), row tiles 1/2/4
    for rows, cols in ((2048, 1024), (1024, 1024), (1024, 3072)):
        out.append((f"Q4_K {rows}x{cols}",) + dot_check(QT.Q4_K, 144, (0, 2), rows, cols, (1, 2, 4))[1:])
    # s39: Q6_K full matrices (attn_v / ffn_down when Q6_K)
    for rows, cols in ((1024, 1024), (1024, 3072)):
        out.append((f"Q6_K {rows}x{cols}",) + dot_check(QT.Q6_K, 210, (208,), rows, cols, (1, 2, 4))[1:])
    for o in out:
        print("matvec", *o)


def test_embed_and_head():
    import gguf
    import gguf_ref as G
    vocab, n = 64, 1024
    tok6 = rand_blocks(vocab * n // 256, 210, (208,)).tobytes()
    tok4 = rand_blocks(vocab * n // 256, 144, (0, 2)).tobytes()
    for name, w, qt in (("Q6_K", tok6, QT.Q6_K), ("Q4_K", tok4, QT.Q4_K)):
        o = dequantize(np.frombuffer(w, np.uint8), qt).reshape(vocab, n).astype(np.float32)
        for t in (0, 1, 31, vocab - 1):
            assert np.array_equal(MV.embed_row(w, n, name, t).view(np.uint32), o[t].view(np.uint32)), (name, t)
    print("embed_row: Q6_K and Q4_K rows bitwise equal to gguf-py dequant")

    with tempfile.TemporaryDirectory() as td:
        for tied in (True, False):
            path = os.path.join(td, f"m{tied}.gguf")
            wr = gguf.GGUFWriter(path, "qwen3")
            wr.add_tensor("token_embd.weight", np.frombuffer(tok6, np.uint8).reshape(vocab, -1), raw_dtype=QT.Q6_K)
            if not tied:
                wr.add_tensor("output.weight", np.frombuffer(tok4, np.uint8).reshape(vocab, -1), raw_dtype=QT.Q4_K)
            wr.write_header_to_file(); wr.write_kv_data_to_file(); wr.write_tensors_to_file(); wr.close()
            f = G.parse_file(path)
            names = [t.name for t in f.tensors] if hasattr(f, "tensors") else list(f.by_name.__self__.tensor_infos)
            chosen, is_tied = MV.lm_head_tensor(names)
            assert is_tied == tied and chosen == ("token_embd.weight" if tied else "output.weight")
            ti = f.by_name(chosen)
            raw = f.tensor_bytes(ti)
            qtype = "Q6_K" if tied else "Q4_K"
            x = rng.standard_normal(n).astype(np.float32)
            logits = MV.matvec(raw, vocab, n, qtype, x)
            ref = oracle_rows(raw, QT.Q6_K if tied else QT.Q4_K, vocab) @ x.astype(np.float64)
            assert int(np.argmax(logits)) == int(np.argmax(ref)) or abs(ref.max() - ref[int(np.argmax(logits))]) < 1e-2 * abs(ref.max())
    try:
        MV.lm_head_tensor(["blk.0.attn_q.weight"])
        raise AssertionError("expected KeyError")
    except KeyError:
        pass
    print("lm_head: tied and untied synthetic GGUFs parsed by gguf_ref, right tensor chosen, logits match")


if __name__ == "__main__":
    test_unpack_vs_scalar()
    test_q8k()
    test_matvec()
    test_embed_and_head()
    print("all matvec tests ok")
