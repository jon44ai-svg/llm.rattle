#!/usr/bin/env python3
"""Range-fetch GGUF header/KV/tensor-info only; never download weights.

For each pinned manifest entry, fetch an initial byte range, parse the
GGUF header from memory, and fetch more (doubling, capped) only if the
header extends past the fetched prefix. Emits JSON summary + markdown.
Proves metadata/arch/tensor-table facts only: NOT full-file sha256,
NOT loadability, NOT generation.
"""
from __future__ import annotations

import collections
import json
import struct
import sys
import urllib.request

META = {0: ("UINT8", "<B"), 1: ("INT8", "<b"), 2: ("UINT16", "<H"),
        3: ("INT16", "<h"), 4: ("UINT32", "<I"), 5: ("INT32", "<i"),
        6: ("FLOAT32", "<f"), 7: ("BOOL", "<B"), 8: ("STRING", None),
        9: ("ARRAY", None), 10: ("UINT64", "<Q"), 11: ("INT64", "<q"),
        12: ("FLOAT64", "<d")}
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

# Jon-approved manifests (specific-model approval; pinned revisions).
MANIFEST = [
    {"label": "qwen4-shard1", "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
     "revision": "3491e7cd686ae33d406931faf76db98fc6cb9c06",
     "file": "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
     "size": 10948032,
     "sha256": "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"},
    {"label": "qwen4-shard2", "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
     "revision": "3491e7cd686ae33d406931faf76db98fc6cb9c06",
     "file": "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
     "size": 27989660224,
     "sha256": "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"},
    {"label": "qwen4-shard3", "repo": "ggml-org/Qwen4-35B-A3B-GGUF",
     "revision": "3491e7cd686ae33d406931faf76db98fc6cb9c06",
     "file": "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
     "size": 4897230240,
     "sha256": "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"},
    {"label": "qwen38-27b", "repo": "unsloth/Qwen3.8-27B-GGUF",
     "revision": "4af51b3542f775b0a8e4b310bfb3f17e01c306c9",
     "file": "Qwen3.8-27B-UD-Q4_K_M.gguf",
     "size": 16564259744,
     "sha256": "1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529"},
]

INITIAL = 64 * 1024 * 1024
CAP = 512 * 1024 * 1024


class NeedMore(Exception):
    pass


class Cur:
    def __init__(self, buf: bytes):
        self.buf, self.pos = buf, 0

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise NeedMore(f"need {self.pos + n} > have {len(self.buf)}")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self) -> str:
        return self.take(self.unpack("<Q")).decode("utf-8", "replace")


def meta_value(cur: Cur, tid: int):
    name, fmt = META[tid]
    if name == "STRING":
        return cur.string()
    if name == "ARRAY":
        elem = cur.unpack("<I")
        count = cur.unpack("<Q")
        return [meta_value(cur, elem) for _ in range(count)]
    return cur.unpack(fmt)


def summarize(v):
    if isinstance(v, list):
        if len(v) <= 16 and all(not isinstance(x, str) or len(x) < 40 for x in v):
            return v
        return f"<array len={len(v)} first={v[:3]!r}>"
    if isinstance(v, str) and len(v) > 200:
        return v[:200] + f"…<len={len(v)}>"
    return v


def parse_header(buf: bytes) -> dict:
    cur = Cur(buf)
    magic = cur.take(4).decode("ascii", "replace")
    if magic != "GGUF":
        raise ValueError(f"bad magic {magic!r}")
    version = cur.unpack("<I")
    n_tensors = cur.unpack("<Q")
    n_kv = cur.unpack("<Q")
    md = {}
    for _ in range(n_kv):
        key = cur.string()
        md[key] = meta_value(cur, cur.unpack("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = cur.string()
        dims = [cur.unpack("<Q") for _ in range(cur.unpack("<I"))]
        tid = cur.unpack("<I")
        offset = cur.unpack("<Q")
        tname, be, bb = GGML.get(tid, (f"TYPE{tid}", 1, 0))
        elems = 1
        for d in dims:
            elems *= d
        tensors.append({"name": name, "dims": dims, "type": tname,
                        "offset": offset, "elems": elems,
                        "bytes": elems // be * bb if bb else None})
    hist = collections.Counter(t["type"] for t in tensors)
    notable = [t for t in tensors
               if any(k in t["name"] for k in
                      ("token_embd", "output", "per_layer", "ple_",
                       "ffn_gate_exps", "ffn_down_exps", "attn_qkv",
                       "ssm_", "hc_", "indexer"))]
    # Dedupe notable by (suffix, dims, type), keep first example.
    seen, notable_uniq = set(), []
    for t in notable:
        suffix = t["name"].split(".", 2)[-1] if t["name"].startswith("blk.") else t["name"]
        key = (suffix, tuple(t["dims"]), t["type"])
        if key not in seen:
            seen.add(key)
            notable_uniq.append(t)
    return {"magic": magic, "version": version, "header_end": cur.pos,
            "metadata": {k: summarize(v) for k, v in md.items()},
            "tensor_count": len(tensors),
            "type_histogram": dict(hist),
            "total_tensor_bytes": sum(t["bytes"] or 0 for t in tensors),
            "total_elems": sum(t["elems"] for t in tensors),
            "notable_tensors": notable_uniq,
            "tensors": tensors}


def fetch_range(url: str, start: int, end: int) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": "llm-rattle-gguf-header-validate/1",
        "Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        if resp.status != 206:
            raise RuntimeError(f"expected 206, got {resp.status} for {url}")
        return resp.read()


def validate_entry(entry: dict) -> dict:
    url = (f"https://huggingface.co/{entry['repo']}/resolve/"
           f"{entry['revision']}/{entry['file']}")
    want = min(INITIAL, entry["size"])
    buf = b""
    while True:
        buf += fetch_range(url, len(buf), want - 1)
        try:
            parsed = parse_header(buf)
            break
        except NeedMore:
            if want >= min(CAP, entry["size"]):
                raise RuntimeError(
                    f"{entry['label']}: header exceeds cap {CAP}")
            want = min(want * 2, CAP, entry["size"])
    return {**entry, "url": url, "fetched_bytes": len(buf), **parsed}


def main() -> int:
    results = [validate_entry(e) for e in MANIFEST]
    with open("later-qwen-headers.json", "w") as fh:
        json.dump(results, fh, indent=1, default=str)
    lines = ["# Later-Qwen GGUF header validation (range-fetch, GH Actions)", ""]
    for r in results:
        md = r["metadata"]
        lines += [f"## {r['label']} — {r['repo']}@{r['revision'][:8]}",
                  f"- file `{r['file']}` size {r['size']} fetched {r['fetched_bytes']} B "
                  f"(header_end {r['header_end']})",
                  f"- arch `{md.get('general.architecture')}` name `{md.get('general.name')}` "
                  f"gguf v{r['version']} tensors {r['tensor_count']} "
                  f"types {r['type_histogram']}",
                  f"- tensor bytes {r['total_tensor_bytes']} elems {r['total_elems']}", ""]
        for k in sorted(md):
            if not k.startswith("tokenizer."):
                lines.append(f"  - `{k}` = {md[k]!r}")
        lines.append("")
    text = "\n".join(lines)
    with open("later-qwen-headers.md", "w") as fh:
        fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
