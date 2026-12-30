#!/usr/bin/env python3
"""s725 gate: synthetic split-GGUF sets + real 882 inventory fixture.

Run: python3 -I loader-qwen4-split/check.py  (standalone, no network)
"""
import collections
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "loader", "gguf"))
from gguf_ref import GGML_TYPES, tensor_byte_size  # noqa: E402
from split_gguf import SplitError, SplitGguf  # noqa: E402

TYPE_ID = {v[0]: k for k, v in GGML_TYPES.items()}
FAIL = []


def check(label, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + label +
          (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(label)


def expect_error(label, prefix, fn):
    try:
        fn()
    except SplitError as e:
        check(label, str(e).startswith(prefix), str(e)[:110])
    except Exception as e:  # wrong exception type is a failure
        check(label, False, f"wrong exception {type(e).__name__}: {e}")
    else:
        check(label, False, "no error raised")


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, metadata, tensors, sparse=False):
    """tensors: [(name, dims, type_name, data_bytes|None)].
    data None + sparse=True: file truncated to span, bytes read as 0."""
    align = 32
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(metadata))]
    for k, v in metadata.items():
        out.append(_s(k))
        if isinstance(v, str):
            out.append(struct.pack("<I", 8) + _s(v))
        elif isinstance(v, float):
            out.append(struct.pack("<I", 6) + struct.pack("<f", v))
        else:
            out.append(struct.pack("<I", 4) + struct.pack("<I", v))
    offset, spans = 0, []
    for name, dims, tname, data in tensors:
        size = tensor_byte_size(name, tuple(dims), TYPE_ID[tname])
        if data is not None:
            assert len(data) == size, (name, len(data), size)
        spans.append((offset, size, data))
        out.append(_s(name) + struct.pack("<I", len(dims)) +
                   b"".join(struct.pack("<Q", d) for d in dims) +
                   struct.pack("<I", TYPE_ID[tname]) +
                   struct.pack("<Q", offset))
        offset += (size + align - 1) // align * align
    header = b"".join(out)
    data_start = (len(header) + align - 1) // align * align
    with open(path, "wb") as f:
        f.write(header + b"\0" * (data_start - len(header)))
        if sparse:
            f.truncate(data_start + offset)
        else:
            for off, size, data in spans:
                f.seek(data_start + off)
                f.write(data if data is not None else b"\0" * size)
    return data_start + offset


def pattern(n, seed):
    return bytes((seed + i * 7) % 251 for i in range(n))


def small_set(d):
    """3 shards, known bytes, split metadata like the real file."""
    meta = {"general.architecture": "qwen4exp", "split.count": 3,
            "split.tensors.count": 5}
    shards = [
        [("token_embd.weight", [64, 8], "Q8_0", pattern(64 * 8 // 32 * 34, 1)),
         ("blk.0.hc_attn_norm.weight", [256], "F32", pattern(1024, 2))],
        [("blk.0.ffn_gate_exps.weight", [256, 4], "Q4_K",
          pattern(4 * 144, 3)),
         ("blk.1.ple_table.weight", [128, 64], "IQ4_NL",
          pattern(128 * 64 // 32 * 18, 4))],
        [("output.weight", [64, 8], "Q8_0", pattern(64 * 8 // 32 * 34, 5))],
    ]
    paths = []
    for i, tensors in enumerate(shards):
        p = os.path.join(d, f"model-{i + 1:05d}-of-00003.gguf")
        write_gguf(p, {**meta, "split.no": i}, tensors)
        paths.append(p)
    return paths, shards


def main():
    with tempfile.TemporaryDirectory() as d:
        paths, shards = small_set(d)
        with SplitGguf.open_first(paths[0]) as g:
            check("H1 open_first resolves 3 shards", len(g) == 5 and
                  g.split_count == 3 and g.architecture == "qwen4exp")
            ok = all(g.read(t[0]) == t[3] for s in shards for t in s)
            check("H1 tensor reads byte-exact all shards", ok)
            r = g.ref("blk.1.ple_table.weight")
            rows = g.read_rows(r.name, 10, 3)
            check("H1 row-range read exact",
                  rows == shards[1][1][3][10 * r.row_bytes:13 * r.row_bytes]
                  and r.shard == 1 and r.type_name == "IQ4_NL")
            expect_error("H3 range reject", "range:",
                         lambda: g.read_rows(r.name, r.n_rows, 1))
            expect_error("H3 unknown tensor reject", "unknown-tensor:",
                         lambda: g.read("nope.weight"))
        expect_error("H3 lone shard rejects incomplete-split",
                     "incomplete-split:", lambda: SplitGguf([paths[0]]))
        expect_error("H3 missing shard file", "missing-shard:",
                     lambda: SplitGguf([paths[0], paths[1],
                                        os.path.join(d, "gone.gguf")]))
        # duplicate split.no: shard2 file presented twice, shard3 absent
        expect_error("H3 duplicate split.no", "split-mismatch:",
                     lambda: SplitGguf([paths[0], paths[1], paths[1]]))
        # duplicate tensor across shards
        dup = os.path.join(d, "dup-00003-of-00003.gguf")
        write_gguf(dup, {"general.architecture": "qwen4exp",
                         "split.count": 3, "split.no": 2,
                         "split.tensors.count": 5},
                   [("token_embd.weight", [64, 8], "Q8_0",
                     pattern(64 * 8 // 32 * 34, 9))])
        expect_error("H3 duplicate tensor", "duplicate-tensor:",
                     lambda: SplitGguf([paths[0], paths[1], dup]))
        # H4: non-split single file
        single = os.path.join(d, "single.gguf")
        write_gguf(single, {"general.architecture": "qwen4exp"},
                   [("output.weight", [64, 8], "Q8_0",
                     pattern(64 * 8 // 32 * 34, 5))])
        with SplitGguf.open_first(single) as g:
            check("H4 non-split single accepts", len(g) == 1 and
                  g.read("output.weight") ==
                  pattern(64 * 8 // 32 * 34, 5))
        # truncated / bad magic
        bad = os.path.join(d, "bad.gguf")
        open(bad, "wb").write(b"NOPE" + b"\0" * 64)
        expect_error("H3 bad magic named", "bad-header:",
                     lambda: SplitGguf([bad]))

        # H2: real 882-tensor inventory as 3 sparse shard headers
        fixture = json.load(open(os.path.join(
            HERE, "..", "later-qwen-fences-s680-s681", "fixture.json")))
        model = [m for m in fixture["models"]
                 if m["label"].startswith("qwen4")][0]
        tensors = model["tensors"]
        check("H2 fixture is 882 tensors", len(tensors) == 882)
        meta = {"general.architecture": "qwen4exp", "split.count": 3,
                "split.tensors.count": 882}
        ipaths = []
        for i in range(3):
            part = tensors[i::3]
            p = os.path.join(d, f"inv-{i + 1:05d}-of-00003.gguf")
            write_gguf(p, {**meta, "split.no": i},
                       [(t["name"], t["dims"], t["type"], None)
                        for t in part], sparse=True)
            ipaths.append(p)
        with SplitGguf(ipaths) as g:
            hist = collections.Counter(r.type_name
                                       for r in g.tensors.values())
            check("H2 inventory accepts, histogram exact",
                  len(g) == 882 and dict(hist) == {
                      "F32": 324, "Q8_0": 304, "BF16": 133,
                      "Q4_K": 120, "IQ4_NL": 1}, str(dict(hist)))
            ple = [r for r in g.tensors.values()
                   if r.type_name == "IQ4_NL"][0]
            row = g.read_rows(ple.name, 12345, 1)
            check("H2 PLE row gather from sparse 11.52GB table",
                  ple.byte_size > 11_000_000_000 and
                  len(row) == ple.row_bytes and set(row) == {0},
                  f"{ple.name} dims={ple.dims} bytes={ple.byte_size} "
                  f"row_bytes={ple.row_bytes} shard={ple.shard}")
        expect_error("H3 lone inventory shard rejects with counts",
                     "incomplete-split:", lambda: SplitGguf([ipaths[0]]))

    print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + str(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
