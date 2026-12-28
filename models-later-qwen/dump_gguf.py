#!/usr/bin/env python3
"""Header-only GGUF dump (metadata + tensor inventory), split-aware.

Reads only the header region via mmap; never materialises weights.
Usage: dump_gguf.py FILE.gguf [FILE2.gguf ...]  -> JSON on stdout.
Tensor byte sizes use ggml block geometry for known types; unknown
type ids are reported, not guessed.
"""
import collections, json, mmap, struct, sys

META = {0: ("UINT8", "<B"), 1: ("INT8", "<b"), 2: ("UINT16", "<H"),
        3: ("INT16", "<h"), 4: ("UINT32", "<I"), 5: ("INT32", "<i"),
        6: ("FLOAT32", "<f"), 7: ("BOOL", "<B"), 8: ("STRING", None),
        9: ("ARRAY", None), 10: ("UINT64", "<Q"), 11: ("INT64", "<q"),
        12: ("FLOAT64", "<d")}
# ggml_type -> (name, block_elems, block_bytes); extended past gguf_ref
GGML = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
        3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
        8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
        11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
        13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
        15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
        17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
        19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18),
        21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
        23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
        26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
        29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
        34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
        39: ("MXFP4", 32, 17)}


class Cur:
    def __init__(self, mm): self.mm, self.pos = mm, 0
    def take(self, n):
        out = self.mm[self.pos:self.pos + n]; self.pos += n; return out
    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]
    def string(self):
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")


def meta_value(cur, tid):
    name, fmt = META[tid]
    if name == "STRING":
        return cur.string()
    if name == "ARRAY":
        elem = cur.unpack("<I"); count = cur.unpack("<Q")
        vals = [meta_value(cur, elem) for _ in range(count)]
        return vals
    return cur.unpack(fmt)


def summarize(v):
    if isinstance(v, list):
        if len(v) <= 16 and all(not isinstance(x, str) or len(x) < 40 for x in v):
            return v
        return f"<array len={len(v)} first={v[:3]!r}>"
    if isinstance(v, str) and len(v) > 200:
        return v[:200] + f"…<len={len(v)}>"
    return v


def dump(path):
    with open(path, "rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        cur = Cur(mm)
        magic = cur.take(4).decode("ascii", "replace")
        version = cur.unpack("<I")
        n_tensors = cur.unpack("<Q"); n_kv = cur.unpack("<Q")
        md = {}
        for _ in range(n_kv):
            key = cur.string(); tid = cur.unpack("<I")
            md[key] = meta_value(cur, tid)
        tensors = []
        for _ in range(n_tensors):
            name = cur.string(); n_dims = cur.unpack("<I")
            dims = [cur.unpack("<Q") for _ in range(n_dims)]
            tid = cur.unpack("<I"); offset = cur.unpack("<Q")
            tname, be, bb = GGML.get(tid, (f"TYPE{tid}", 1, 0))
            elems = 1
            for d in dims: elems *= d
            nbytes = elems // be * bb if bb else None
            tensors.append({"name": name, "dims": dims, "type": tname,
                            "offset": offset, "bytes": nbytes, "elems": elems})
        header_end = cur.pos
    hist = collections.Counter(t["type"] for t in tensors)
    hist_bytes = collections.Counter()
    for t in tensors:
        if t["bytes"]: hist_bytes[t["type"]] += t["bytes"]
    return {"path": path, "magic": magic, "version": version,
            "header_end": header_end,
            "metadata": {k: summarize(v) for k, v in md.items()},
            "tensor_count": len(tensors),
            "type_histogram": dict(hist),
            "type_bytes": dict(hist_bytes),
            "total_tensor_bytes": sum(t["bytes"] or 0 for t in tensors),
            "total_elems": sum(t["elems"] for t in tensors),
            "tensors": tensors}


if __name__ == "__main__":
    out = [dump(p) for p in sys.argv[1:]]
    json.dump(out, sys.stdout, indent=1, default=str)
    print()
