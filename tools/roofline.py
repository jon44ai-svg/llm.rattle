#!/usr/bin/env python3
"""Roofline accounting for decode (s785; feeds s750 bench reports).

Decode is ~1 FLOP/byte: each token streams (almost) every weight once,
plus the whole KV cache for attention. So

    tok/s <= measured_BW / bytes_per_token
    bytes_per_token = weight_bytes + kv_bytes(ctx)

weight_bytes: every tensor in the GGUF, except token_embd counted once
(it is the tied output head, read fully per token; the embedding row
lookup is negligible). Norms/biases included (tiny, but exact).
kv_bytes(ctx) = ctx * layers * kv_heads * head_dim * 2 (K and V)
                * bytes_per_elem   (f32 = 4 shipped default, f16 = 2,
                q8 = q8_0 blocks, 34 B per 32 elems = 1.0625 B/elem;
                budget only, s777 -- no q8 KV in the engine yet)

Usage:
  roofline.py MODEL.gguf [--bw-gbs X] [--ctx 128,512,1024]
              [--kv f32|f16|q8] [--tok-s name=22.17 ...]
Prints bytes/token, roof tok/s at --bw-gbs, and for each --tok-s the
effective GB/s and % of roof. BW and tok/s MUST be same machine+threads;
this tool cannot check that — labels are the caller's job (CLAUDE rule 14).
"""
import argparse, struct, sys

# ggml type -> (block_elems, block_bytes)
TYPES = {0:(1,4),1:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(32,24),
         8:(32,34),10:(256,84),11:(256,110),12:(256,144),13:(256,176),
         14:(256,210),15:(256,292),20:(32,18),30:(1,2)}
TYPE_NAMES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",
              10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",
              20:"IQ4_NL",30:"BF16"}
KV_SCALAR = {0:("B",1),1:("b",1),2:("H",2),3:("h",2),4:("I",4),5:("i",4),
             6:("f",4),7:("B",1),10:("Q",8),11:("q",8),12:("d",8)}

class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")
    def read(self, fmt):
        return struct.unpack("<" + fmt, self.f.read(struct.calcsize(fmt)))[0]
    def string(self):
        n = self.read("Q")
        return self.f.read(n).decode("utf-8", "replace")
    def kv_value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.read("I"), self.read("Q")
            return [self.kv_value(et) for _ in range(n)]
        fmt, _ = KV_SCALAR[t]
        return self.read(fmt)

def parse_gguf(path):
    r = Reader(path)
    magic = r.f.read(4)
    if magic != b"GGUF":
        sys.exit(f"not GGUF: {magic!r}")
    version, n_tensors, n_kv = r.read("I"), r.read("Q"), r.read("Q")
    meta = {}
    for _ in range(n_kv):
        key, t = r.string(), r.read("I")
        meta[key] = r.kv_value(t)
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.read("Q") for _ in range(r.read("I"))]
        ttype, _offset = r.read("I"), r.read("Q")
        elems = 1
        for d in dims:
            elems *= d
        if ttype not in TYPES:
            sys.exit(f"unknown ggml type {ttype} on {name}")
        be, bb = TYPES[ttype]
        tensors.append((name, dims, ttype, elems // be * bb))
    return version, meta, tensors

def arch(meta):
    p = meta.get("general.architecture", "")
    g = lambda suffix, default=None: meta.get(f"{p}.{suffix}", default)
    layers, kv_heads = g("block_count"), g("attention.head_count_kv")
    head_dim = g("attention.key_length")
    if head_dim is None and g("embedding_length") and g("attention.head_count"):
        head_dim = g("embedding_length") // g("attention.head_count")
    return p, layers, kv_heads, head_dim

def kv_bytes_per_ctx_token(layers, kv_heads, head_dim, kv):
    """Exact KV bytes read per decode token, per token of context."""
    elems = layers * kv_heads * head_dim * 2  # K and V
    if kv == "q8":  # q8_0: 34 B block (f16 scale + 32 int8) per 32 elems
        if elems % 32:
            sys.exit(f"q8_0 KV needs elems % 32 == 0, got {elems}")
        return elems // 32 * 34
    return elems * (4 if kv == "f32" else 2)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--bw-gbs", type=float, help="measured BW, same machine+threads")
    ap.add_argument("--ctx", default="128,512,1024,4096")
    ap.add_argument("--kv", choices=["f32", "f16", "q8"], default="f32")
    ap.add_argument("--tok-s", action="append", default=[],
                    metavar="NAME=TOK/S", help="repeatable; ctx = first --ctx")
    a = ap.parse_args()

    version, meta, tensors = parse_gguf(a.model)
    p, layers, kv_heads, head_dim = arch(meta)
    by_type = {}
    for _name, _dims, t, b in tensors:
        by_type[t] = by_type.get(t, 0) + b
    weight = sum(b for *_x, b in tensors)
    print(f"model arch={p} gguf_v{version} tensors={len(tensors)} "
          f"layers={layers} kv_heads={kv_heads} head_dim={head_dim}")
    for t, b in sorted(by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {TYPE_NAMES.get(t, t):8s} {b:>14,} B")
    print(f"weight bytes/token (all tensors, tied head once): {weight:,} B "
          f"= {weight/1e6:.1f} MB")
    per_ctx = kv_bytes_per_ctx_token(layers, kv_heads, head_dim, a.kv)
    print(f"KV bytes/token: {per_ctx:,} B per ctx token ({a.kv})")
    ctxs = [int(c) for c in a.ctx.split(",")]
    for ctx in ctxs:
        total = weight + per_ctx * ctx
        line = f"ctx={ctx:<6d} bytes/token={total:,} ({total/1e6:.1f} MB, " \
               f"KV {100*per_ctx*ctx/total:.1f}%)"
        if a.bw_gbs:
            line += f"  roof @ {a.bw_gbs} GB/s = {a.bw_gbs*1e9/total:.2f} tok/s"
        print(line)
    ctx0 = ctxs[0]
    total0 = weight + per_ctx * ctx0
    for spec in a.tok_s:
        name, _, val = spec.partition("=")
        tok = float(val)
        eff = tok * total0 / 1e9
        line = f"{name}: {tok} tok/s @ctx{ctx0} -> effective {eff:.2f} GB/s"
        if a.bw_gbs:
            line += f" = {100*eff/a.bw_gbs:.1f}% of roof ({a.bw_gbs} GB/s)"
        print(line)

if __name__ == "__main__":
    main()
