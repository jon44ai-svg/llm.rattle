#!/usr/bin/env python3
"""Independent Python oracle: GGUF -> Q4_K dequant -> Qwen3 forward -> greedy.

Parses the GGUF itself (no code shared with gen_gguf.py beyond the format),
dequantizes Q4_K exactly as ggml dequantize_row_q4_K
(w = d*scale*u - dmin*min per 32-wide subblock, nibble order low-then-high
per 64 group), runs the transformer in f64 (QK-norm before NeoX RoPE,
GQA contiguous grouping, SwiGLU, tied embeddings), prefill-as-decode over
the prompt then greedy argmax fed back, EOS stop.

Output protocol (shared with engine.rt):
  config H=.. L=.. NQ=.. NKV=.. D=.. I=.. V=.. tied=.. bos=.. eos=..
  step <pos> <in_tok> <argmax> <top1:.10f> <top2:.10f>
  vals logits <pos> <i> <value:.10f>
  gen <i> <tok>
  checksum <float:.10f>   sum over steps (pos+1) * sum_i (i+1)*logit_i
  done gen=<n>

Usage: oracle.py <file.gguf> [prompt_csv] [gen_count]
Defaults: prompt 2,10,20,30 (im_start + 3), gen 20.
"""
import math
import struct
import sys

import numpy as np

META_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 14: (256, 210)}


class Cur:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def take(self, n):
        out = self.buf[self.pos:self.pos + n]
        assert len(out) == n, "truncated GGUF"
        self.pos += n
        return out

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode()

    def value(self, tid):
        if tid == 4:
            return self.u32()
        if tid == 5:
            return struct.unpack("<i", self.take(4))[0]
        if tid == 6:
            return struct.unpack("<f", self.take(4))[0]
        if tid == 7:
            return bool(self.take(1)[0])
        if tid == 8:
            return self.string()
        if tid == 9:
            elem, count = self.u32(), self.u64()
            return [self.value(elem) for _ in range(count)]
        assert tid in META_SIZE, f"meta type {tid}"
        return self.take(META_SIZE[tid])


def parse(buf):
    cur = Cur(buf)
    assert cur.take(4) == b"GGUF"
    version = cur.u32()
    assert version in (2, 3), version
    n_tensors, n_kv = cur.u64(), cur.u64()
    meta = {}
    for _ in range(n_kv):
        key = cur.string()
        meta[key] = cur.value(cur.u32())
    tensors = {}
    for _ in range(n_tensors):
        name = cur.string()
        dims = [cur.u64() for _ in range(cur.u32())]
        tid, offset = cur.u32(), cur.u64()
        tensors[name] = (dims, tid, offset)
    align = meta.get("general.alignment", 32)
    data_start = (cur.pos + align - 1) // align * align
    return meta, tensors, data_start


def scale_min(packed, j):
    """ggml get_scale_min_k4."""
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    return ((packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4))


def dequant_q4k(data, n):
    assert n % 256 == 0 and len(data) == n // 256 * 144
    out = np.empty(n, dtype=np.float64)
    for b in range(n // 256):
        blk = data[b * 144:(b + 1) * 144]
        d, dmin = struct.unpack("<ee", blk[0:4])
        for j in range(8):
            sc, mn = scale_min(blk[4:16], j)
            for lane in range(32):
                i = 32 * j + lane
                byte = blk[16 + 32 * (i // 64) + (i % 32)]
                u = (byte & 0x0F) if i % 64 < 32 else (byte >> 4)
                out[b * 256 + i] = d * sc * u - dmin * mn
    return out


def load(buf):
    meta, tensors, data_start = parse(buf)
    assert meta["general.architecture"] == "qwen3"
    cfg = dict(
        H=meta["qwen3.embedding_length"], L=meta["qwen3.block_count"],
        I=meta["qwen3.feed_forward_length"], NQ=meta["qwen3.attention.head_count"],
        NKV=meta["qwen3.attention.head_count_kv"],
        D=meta["qwen3.attention.key_length"],
        eps=meta["qwen3.attention.layer_norm_rms_epsilon"],
        theta=meta["qwen3.rope.freq_base"],
        bos=meta.get("tokenizer.ggml.bos_token_id"),
        eos=meta.get("tokenizer.ggml.eos_token_id"),
        add_bos=meta.get("tokenizer.ggml.add_bos_token", False),
        tied="output.weight" not in tensors,
    )
    weights = {}
    for name, (dims, tid, offset) in tensors.items():
        n = math.prod(dims)
        elems, bbytes = BLOCK[tid]
        raw = buf[data_start + offset:data_start + offset + n // elems * bbytes]
        if tid == 0:
            flat = np.frombuffer(raw, dtype="<f4").astype(np.float64)
        elif tid == 12:
            flat = dequant_q4k(raw, n)
        else:
            raise AssertionError(f"{name}: oracle supports F32/Q4_K only, got type {tid}")
        # ggml dims are innermost-first: matrix is [dims[1]][dims[0]]
        weights[name] = flat.reshape(dims[1], dims[0]) if len(dims) == 2 else flat
    cfg["V"] = tensors["token_embd.weight"][0][1]
    return cfg, weights


def rmsnorm(x, w, eps):
    return x * w / math.sqrt(float(np.mean(x * x)) + eps)


def rope(v, pos, nheads, D, theta):
    out = v.copy()
    for j in range(nheads):
        base = j * D
        for i in range(D // 2):
            freq = theta ** (-2.0 * i / D)
            c, s = math.cos(pos * freq), math.sin(pos * freq)
            a, b = v[base + i], v[base + i + D // 2]  # NeoX rotate-half
            out[base + i] = a * c - b * s
            out[base + i + D // 2] = b * c + a * s
    return out


def run(cfg, w, prompt, gen_count):
    H, L, NQ, NKV, D, V = cfg["H"], cfg["L"], cfg["NQ"], cfg["NKV"], cfg["D"], cfg["V"]
    eps, theta = cfg["eps"], cfg["theta"]
    if cfg["add_bos"] and cfg["bos"] is not None and prompt[0] != cfg["bos"]:
        prompt = [cfg["bos"]] + prompt
    emb = w["token_embd.weight"]
    wout = emb if cfg["tied"] else w["output.weight"]
    cap = len(prompt) + gen_count
    kcache = np.zeros((L, NKV, cap, D))
    vcache = np.zeros((L, NKV, cap, D))
    group = NQ // NKV

    def forward(tok, pos):
        x = emb[tok].copy()
        for li in range(L):
            p = f"blk.{li}."
            h = rmsnorm(x, w[p + "attn_norm.weight"], eps)
            q = w[p + "attn_q.weight"] @ h
            k = w[p + "attn_k.weight"] @ h
            v = w[p + "attn_v.weight"] @ h
            q = np.concatenate([rmsnorm(q[j*D:(j+1)*D], w[p + "attn_q_norm.weight"], eps)
                                for j in range(NQ)])
            k = np.concatenate([rmsnorm(k[j*D:(j+1)*D], w[p + "attn_k_norm.weight"], eps)
                                for j in range(NKV)])
            q, k = rope(q, pos, NQ, D, theta), rope(k, pos, NKV, D, theta)
            for j in range(NKV):
                kcache[li, j, pos] = k[j*D:(j+1)*D]
                vcache[li, j, pos] = v[j*D:(j+1)*D]
            attn = np.zeros(NQ * D)
            for j in range(NQ):
                kv = j // group
                scores = np.array([float(q[j*D:(j+1)*D] @ kcache[li, kv, s]) / math.sqrt(D)
                                   for s in range(pos + 1)])
                e = np.exp(scores - scores.max())
                pr = e / e.sum()
                for s in range(pos + 1):
                    attn[j*D:(j+1)*D] += pr[s] * vcache[li, kv, s]
            x = x + w[p + "attn_output.weight"] @ attn
            h2 = rmsnorm(x, w[p + "ffn_norm.weight"], eps)
            gate, up = w[p + "ffn_gate.weight"] @ h2, w[p + "ffn_up.weight"] @ h2
            act = (gate / (1.0 + np.exp(-gate))) * up
            x = x + w[p + "ffn_down.weight"] @ act
        return wout @ rmsnorm(x, w["output_norm.weight"], eps)

    lines = [f"config H={H} L={L} NQ={NQ} NKV={NKV} D={D} I={cfg['I']} V={V} "
             f"tied={str(cfg['tied']).lower()} bos={cfg['bos']} eos={cfg['eos']}"]
    generated, feed, pos, checksum = [], list(prompt), 0, 0.0
    while len(generated) < gen_count:
        tok = feed.pop(0)
        assert 0 <= tok < V
        logits = forward(tok, pos)
        order = np.argsort(-logits, kind="stable")
        nxt = int(order[0])
        lines.append(f"step {pos} {tok} {nxt} {logits[order[0]]:.10f} {logits[order[1]]:.10f}")
        for i, val in enumerate(logits):
            lines.append(f"vals logits {pos} {i} {val:.10f}")
        checksum += (pos + 1) * float(np.dot(np.arange(1, V + 1), logits))
        pos += 1
        if pos >= len(prompt):
            generated.append(nxt)
            if nxt == cfg["eos"]:
                break
            if len(generated) < gen_count:
                feed.append(nxt)
    for i, t in enumerate(generated):
        lines.append(f"gen {i} {t}")
    lines.append(f"checksum {checksum:.10f}")
    lines.append(f"done gen={len(generated)}")
    return lines, generated


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "synthetic.gguf"
    prompt = ([int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2
              else [2, 10, 20, 30])
    gen_count = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    with open(path, "rb") as f:
        cfg, w = load(f.read())
    lines, generated = run(cfg, w, prompt, gen_count)
    sys.stdout.write("\n".join(lines) + "\n")
    print(f"# oracle gen={generated}", file=sys.stderr)


if __name__ == "__main__":
    main()
