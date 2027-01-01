#!/usr/bin/env python3
"""f64 oracle for the s726 qwen4exp trunk candidate (synthetic scale).

Independent GGUF parser + dequant (F32/F16/BF16/Q8_0/Q4_K/IQ4_NL,
flat-stream blocks) + forward implementing the s115 semantics
(archive/qwen4-synth-s115/model.py, llama.cpp qwen4exp.cpp) driven
by the tensors/metadata in the file: HC mix/combine, gated delta
net (sigmoid gate), full attn (doubled Q|gate, QK-norm, partial
IMROPE, sigmoid gate) + QSA pooled indexer, PLE n-gram, MoE
top-k renormalised + shared expert sigmoid, untied/tied head.
Same CLI/output protocol as engine_qwen4 (engine-synth format).
Shares the spec reading with the engine; check.py additionally
anchors the all-F32 fixture directly against s115 model.py.
"""
import math
import struct
import sys
from operator import mul

IQ4_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10,
              1, 13, 25, 38, 53, 69, 89, 113]
BLOCK = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144),
         20: (32, 18), 30: (1, 2)}


def dequant(tid, data, n):
    if tid == 0:
        return list(struct.unpack(f"<{n}f", data[:4 * n]))
    if tid == 1:
        return list(struct.unpack(f"<{n}e", data[:2 * n]))
    if tid == 30:  # BF16
        return [struct.unpack("<f", struct.pack("<I", h << 16))[0]
                for h in struct.unpack(f"<{n}H", data[:2 * n])]
    out = [0.0] * n
    if tid == 8:  # Q8_0
        for b in range(n // 32):
            d = struct.unpack("<e", data[b * 34:b * 34 + 2])[0]
            qs = struct.unpack("<32b", data[b * 34 + 2:b * 34 + 34])
            for j in range(32):
                out[b * 32 + j] = d * qs[j]
        return out
    if tid == 20:  # IQ4_NL
        for b in range(n // 32):
            d = struct.unpack("<e", data[b * 18:b * 18 + 2])[0]
            for j in range(16):
                byte = data[b * 18 + 2 + j]
                out[b * 32 + j] = d * IQ4_VALUES[byte & 0xF]
                out[b * 32 + j + 16] = d * IQ4_VALUES[byte >> 4]
        return out
    if tid == 12:  # Q4_K
        def scale_min(packed, j):
            if j < 4:
                return packed[j] & 63, packed[j + 4] & 63
            return ((packed[j + 4] & 0xF) | ((packed[j - 4] >> 6) << 4),
                    (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4))
        for b in range(n // 256):
            base = b * 144
            d, dmin = struct.unpack("<ee", data[base:base + 4])
            packed = data[base + 4:base + 16]
            for i in range(256):
                byte = data[base + 16 + 32 * (i // 64) + (i % 32)]
                u = byte & 0xF if i % 64 < 32 else byte >> 4
                sc, mn = scale_min(packed, i // 32)
                out[b * 256 + i] = d * sc * u - dmin * mn
        return out
    raise ValueError(f"unsupported ggml type {tid}")


def parse_gguf(path):
    data = open(path, "rb").read()
    assert data[:4] == b"GGUF", "bad magic"
    pos = 4
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", data, pos)
    pos += 20
    assert version in (2, 3)

    def rd_str(p):
        n = struct.unpack_from("<Q", data, p)[0]
        return data[p + 8:p + 8 + n].decode(), p + 8 + n

    def rd_val(p, tid):
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
               6: "<f", 10: "<Q", 11: "<q", 12: "<d"}
        if tid == 7:
            return data[p] != 0, p + 1
        if tid == 8:
            return rd_str(p)
        if tid == 9:
            elem, count = struct.unpack_from("<IQ", data, p)
            p += 12
            vals = []
            for _ in range(count):
                v, p = rd_val(p, elem)
                vals.append(v)
            return vals, p
        return struct.unpack_from(fmt[tid], data, p)[0], p + struct.calcsize(fmt[tid])

    md = {}
    for _ in range(n_kv):
        key, pos = rd_str(pos)
        tid = struct.unpack_from("<I", data, pos)[0]
        md[key], pos = rd_val(pos + 4, tid)
    tensors = {}
    for _ in range(n_tensors):
        name, pos = rd_str(pos)
        n_dims = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims = struct.unpack_from(f"<{n_dims}Q", data, pos)
        pos += 8 * n_dims
        tid, offset = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors[name] = (dims, tid, offset)
    align = md.get("general.alignment", 32)
    data_start = (pos + align - 1) // align * align
    weights = {}
    for name, (dims, tid, offset) in tensors.items():
        n = math.prod(dims)
        be, bb = BLOCK[tid]
        assert n % be == 0, name
        raw = data[data_start + offset:data_start + offset + n // be * bb]
        weights[name] = (dims, dequant(tid, raw, n))
    return md, weights


def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0 else math.exp(x) / (1.0 + math.exp(x))


def silu(x):
    return x * sigmoid(x)


class Oracle:
    def __init__(self, path):
        md, self.w = parse_gguf(path)
        P = "qwen4exp."
        assert md["general.architecture"] == "qwen4exp"
        g = lambda k, d=None: md.get(P + k, d)  # noqa: E731
        self.H = g("embedding_length")
        self.L = g("block_count") - g("nextn_predict_layers", 0)
        self.hc, self.lr = g("hyper_connection.count"), g("hyper_connection.low_rank")
        self.nq, self.nkv = g("attention.head_count"), g("attention.head_count_kv")
        self.d = g("attention.key_length")
        self.rope_dim, self.theta = g("rope.dimension_count"), g("rope.freq_base")
        self.eps = g("attention.layer_norm_rms_epsilon")
        self.conv_k, self.nk = g("ssm.conv_kernel"), g("ssm.group_count")
        self.nv, self.sd = g("ssm.time_step_rank"), g("ssm.state_size")
        self.idx_h = g("attention.indexer.head_count")
        self.idx_d = g("attention.indexer.key_length")
        self.topk = g("attention.indexer.top_k")
        ratios = g("attention.compress_ratios")
        interval = g("full_attention_interval", 4)
        rec = g("attention.recurrent_layers")
        self.recurrent = ([bool(x) for x in rec[:self.L]] if rec is not None
                          else [(i + 1) % interval != 0 for i in range(self.L)])
        self.ratio = 0
        if ratios is not None:
            nz = {r for r in ratios if r}
            assert len(nz) <= 1
            self.ratio = nz.pop() if nz else 0
        self.E, self.used = g("expert_count", 0), g("expert_used_count", 0)
        fe = g("expert_feed_forward_length")
        if isinstance(fe, list):
            self.fe = fe[:self.L]
        elif fe is not None:
            self.fe = [fe] * self.L
        else:
            self.fe = [g("feed_forward_length") // max(self.used, 1)] * self.L
        self.ffn = g("feed_forward_length", 0)
        self.shexp = g("expert_shared_feed_forward_length", self.ffn)
        self.vocab = self.w["token_embd.weight"][0][1]
        self.tied = "output.weight" not in self.w
        self.bos = md.get("tokenizer.ggml.bos_token_id")
        self.eos = md.get("tokenizer.ggml.eos_token_id")
        self.add_bos = md.get("tokenizer.ggml.add_bos_token", False)
        self.context = g("context_length")
        # PLE
        self.ple_layer = -1
        if P + "ple.layers" in md:
            self.ple_layer = g("ple.layers")[0]
            self.ple_ngram = g("ple.ngram_size")
            self.ple_heads = (self.ple_ngram - 1) * g("ple.heads_per_ngram")
            self.ple_per = g("ple.heads_per_ngram")
            self.ple_dim = g("embedding_length_per_layer_input")
            self.ple_conv_k = g("ple.conv_kernel")
            self.ple_eos = g("ple.eos_token_id")
            self.ple_mult = g("ple.layer_multipliers")
            self.ple_off = g("ple.head_offsets")
            self.ple_vocab = g("ple.head_vocab_sizes")
            scale = self.w.get("per_layer_token_embd.scale")
            self.ple_scale = scale[1][0] if scale else 1.0

    # weight views: (flat list, row0, rows, cols)
    def view(self, name, rows, cols, row0=0):
        dims, flat = self.w[name]
        assert len(flat) >= (row0 + rows) * cols, name
        return (flat, row0, rows, cols)

    def matvec(self, v, x):
        flat, row0, rows, cols = v
        return [sum(map(mul, flat[(row0 + r) * cols:(row0 + r + 1) * cols], x))
                for r in range(rows)]

    def vec(self, name, n, off=0):
        return self.w[name][1][off:off + n]

    def hc_views(self, prefix):
        hcd = self.hc * self.H
        norm = self.vec(prefix + "norm.weight", hcd)
        up = self.view(prefix + "up.weight", hcd, self.lr)
        if prefix + "down_inject.weight" in self.w:
            down = self.view(prefix + "down_inject.weight", self.lr, hcd)
            inject = self.view(prefix + "down_inject.weight", self.hc, hcd,
                               row0=self.lr)
        elif prefix + "inject.weight" in self.w:
            down = self.view(prefix + "down.weight", self.lr, hcd)
            inject = self.view(prefix + "inject.weight", self.hc, hcd)
        else:
            down = self.view(prefix + "down.weight", self.lr, hcd)
            inject = None
        return norm, down, up, inject

    def rmsnorm(self, x, w):
        s = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + self.eps)
        return [v * s * wi for v, wi in zip(x, w)]

    def rope(self, x, pos):
        # NEOX half-split pairing (ggml MROPE/IMROPE ordering, s736);
        # interleaved pairing diverges from llama at pos>=1.
        out = list(x)
        half = self.rope_dim // 2
        for i in range(half):
            ang = pos * self.theta ** (-2.0 * i / self.rope_dim)
            ca, sa = math.cos(ang), math.sin(ang)
            a, b = x[i], x[i + half]
            out[i] = a * ca - b * sa
            out[i + half] = a * sa + b * ca
        return out

    def hc_mix(self, res, views):
        norm, down, up, inject = views
        hc, H = self.hc, self.H
        xn = [self.rmsnorm(res[s], norm[s * H:(s + 1) * H]) for s in range(hc)]
        flat = [v for s in range(hc) for v in xn[s]]
        lo = [silu(v / hc) for v in self.matvec(down, flat)]
        gate = self.matvec(up, lo)
        mixed = [sum(sigmoid(gate[s * H + i]) * xn[s][i]
                     for s in range(hc)) / hc for i in range(H)]
        inj = ([v / hc for v in self.matvec(inject, flat)]
               if inject is not None else None)
        return mixed, inj

    @staticmethod
    def hc_combine(res, cur, inject):
        return [[res[s][i] + 2.0 * sigmoid(inject[s]) * cur[i]
                 for i in range(len(cur))] for s in range(len(res))]

    def ple_rows(self, token, prev):
        n, eos = self.ple_ngram, self.ple_eos
        ctx, cut = [token], False
        for s_ in range(1, n):
            t = prev[-s_] if s_ <= len(prev) else None
            if cut or t is None or t == eos:
                cut = True
                ctx.append(eos)
            else:
                ctx.append(t)
        rows = []
        for gram in range(2, n + 1):
            mixed = (ctx[0] * self.ple_mult[0]) & (2**64 - 1)
            for j in range(1, gram):
                mixed ^= (ctx[j] * self.ple_mult[j]) & (2**64 - 1)
            for gg in range(self.ple_per):
                h = (gram - 2) * self.ple_per + gg
                rows.append(mixed % self.ple_vocab[h] + self.ple_off[h])
        return rows

    def ple_apply(self, res, token, state, il):
        hc, H, p = self.hc, self.H, f"blk.{il}."
        rows = self.ple_rows(token, state["prev"])
        table = self.w["per_layer_token_embd.weight"][1]
        emb = [self.ple_scale * table[r * self.ple_dim + i]
               for r in rows for i in range(self.ple_dim)]
        key = self.matvec(self.view(p + "ple_key.weight", hc * H, H), emb)
        value = self.matvec(self.view(p + "ple_value.weight", H, H), emb)

        def grouped(x, name):
            w = self.vec(name, hc * H)
            return [v for s_ in range(hc)
                    for v in self.rmsnorm(x[s_ * H:(s_ + 1) * H],
                                          w[s_ * H:(s_ + 1) * H])]

        key_n = grouped(key, p + "ple_norm_key.weight")
        query_n = grouped([v for s_ in range(hc) for v in res[s_]],
                          p + "ple_norm_query.weight")
        gated = []
        for s_ in range(hc):
            dot = sum(map(mul, key_n[s_ * H:(s_ + 1) * H],
                          query_n[s_ * H:(s_ + 1) * H])) / math.sqrt(H)
            gate = sigmoid(math.copysign(math.sqrt(max(abs(dot), 1e-6)), dot))
            gated.extend(gate * v for v in value)
        normalized = grouped(gated, p + "ple_norm_conv.weight")
        hist = state["ple_hist"]
        dil, K = self.ple_ngram, self.ple_conv_k
        conv_w = self.w[p + "ple_conv1d.weight"][1]  # flat ch*K+k
        conv_out = []
        for ch in range(hc * H):
            acc = 0.0
            for k in range(K):
                back = (K - 1 - k) * dil
                src = normalized if back == 0 else hist[-back]
                acc += conv_w[ch * K + k] * src[ch]
            conv_out.append(silu(acc))
        state["ple_hist"] = (hist + [normalized])[-len(hist):] if hist else []
        return [[res[s_][i] + gated[s_ * H + i] + conv_out[s_ * H + i]
                 for i in range(H)] for s_ in range(hc)]

    def linear_layer(self, x, il, st):
        p = f"blk.{il}."
        nk, nv, d = self.nk, self.nv, self.sd
        conv_dim = 2 * nk * d + nv * d
        if p + "attn_qkv_gate.weight" in self.w:
            qkv = self.matvec(self.view(p + "attn_qkv_gate.weight",
                                        conv_dim, self.H), x)
            z = self.matvec(self.view(p + "attn_qkv_gate.weight",
                                      nv * d, self.H, row0=conv_dim), x)
        else:
            qkv = self.matvec(self.view(p + "attn_qkv.weight", conv_dim, self.H), x)
            z = self.matvec(self.view(p + "attn_gate.weight", nv * d, self.H), x)
        if p + "ssm_beta_alpha.weight" in self.w:
            beta_raw = self.matvec(self.view(p + "ssm_beta_alpha.weight",
                                             nv, self.H), x)
            alpha = self.matvec(self.view(p + "ssm_beta_alpha.weight",
                                          nv, self.H, row0=nv), x)
        else:
            beta_raw = self.matvec(self.view(p + "ssm_beta.weight", nv, self.H), x)
            alpha = self.matvec(self.view(p + "ssm_alpha.weight", nv, self.H), x)
        conv_w = self.w[p + "ssm_conv1d.weight"][1]  # flat ch*K+k
        rows = st["conv_window"] + [qkv]
        conv = [silu(sum(conv_w[ch * self.conv_k + k] * rows[k][ch]
                         for k in range(self.conv_k)))
                for ch in range(conv_dim)]
        st["conv_window"] = rows[-(self.conv_k - 1):] if self.conv_k > 1 else []

        def l2norm(v):
            n = math.sqrt(sum(t * t for t in v))
            return [t / max(n, self.eps) for t in v]

        q = [l2norm(conv[h * d:(h + 1) * d]) for h in range(nk)]
        kk = [l2norm(conv[(nk + h) * d:(nk + h + 1) * d]) for h in range(nk)]
        v = [conv[(2 * nk + h) * d:(2 * nk + h + 1) * d] for h in range(nv)]
        ssm_a = self.vec(p + "ssm_a", nv)
        ssm_dt = self.vec(p + "ssm_dt.bias", nv)
        ssm_norm = self.vec(p + "ssm_norm.weight", d)
        out = []
        for h in range(nv):
            kh, qh = kk[h % nk], q[h % nk]
            S = st["S"][h]
            decay = math.exp(ssm_a[h] * (math.log1p(math.exp(alpha[h] + ssm_dt[h]))
                                         if alpha[h] + ssm_dt[h] < 30
                                         else alpha[h] + ssm_dt[h]))
            beta = sigmoid(beta_raw[h])
            delta = [beta * (v[h][j] - decay * sum(S[i][j] * kh[i]
                                                   for i in range(d)))
                     for j in range(d)]
            for i in range(d):
                for j in range(d):
                    S[i][j] = S[i][j] * decay + kh[i] * delta[j]
            oh = [sum(S[i][j] * qh[i] for i in range(d)) / math.sqrt(d)
                  for j in range(d)]
            oh = self.rmsnorm(oh, ssm_norm)
            out.extend(oh[j] * sigmoid(z[h * d + j]) for j in range(d))
        return self.matvec(self.view(p + "ssm_out.weight", self.H, nv * d), out)

    def qsa_selection(self, x, il, st, pos):
        p = f"blk.{il}."
        n_ctx = pos + 1
        if self.ratio == 0:
            return list(range(n_ctx))
        ratio = self.ratio
        n_blocks = n_ctx // ratio
        tail = list(range(n_blocks * ratio, n_ctx))
        if n_blocks == 0:
            return tail
        q_raw = self.matvec(self.view(p + "indexer.q_proj.weight",
                                      self.idx_h * self.idx_d, self.H), x)
        q_norm = self.vec(p + "indexer.q_norm.weight", self.idx_d)
        k_norm = self.vec(p + "indexer.k_norm.weight", self.idx_d)
        q = [self.rope(self.rmsnorm(q_raw[h * self.idx_d:(h + 1) * self.idx_d],
                                    q_norm), pos)
             for h in range(self.idx_h)]
        scores = []
        for b in range(n_blocks):
            mean = [sum(st["idx_raw"][b * ratio + m][i] for m in range(ratio))
                    / ratio for i in range(self.idx_d)]
            pooled = self.rope(self.rmsnorm(mean, k_norm), b * ratio)
            scores.append(sum(max(sum(map(mul, qh, pooled)), 0.0) for qh in q)
                          / math.sqrt(self.idx_d))
        n_top = min(n_blocks, self.topk // ratio)
        top = sorted(range(n_blocks), key=lambda b: (-scores[b], b))[:n_top]
        return sorted([b * ratio + m for b in top for m in range(ratio)] + tail)

    def full_layer(self, x, il, st, pos):
        p = f"blk.{il}."
        nh, nkv, d = self.nq, self.nkv, self.d
        st["idx_raw"].append(self.matvec(
            self.view(p + "indexer.k_proj.weight", self.idx_d, self.H), x))
        cells = self.qsa_selection(x, il, st, pos)
        if p + "attn_qkv.weight" in self.w:
            fused = self.matvec(self.view(
                p + "attn_qkv.weight", 2 * nh * d + 2 * nkv * d, self.H), x)
            qfull = fused[:2 * nh * d]
            kraw = fused[2 * nh * d:2 * nh * d + nkv * d]
            vraw = fused[2 * nh * d + nkv * d:]
        else:
            qfull = self.matvec(self.view(p + "attn_q.weight", 2 * nh * d, self.H), x)
            kraw = self.matvec(self.view(p + "attn_k.weight", nkv * d, self.H), x)
            vraw = self.matvec(self.view(p + "attn_v.weight", nkv * d, self.H), x)
        q_norm = self.vec(p + "attn_q_norm.weight", d)
        k_norm = self.vec(p + "attn_k_norm.weight", d)
        st["K"].append([self.rope(self.rmsnorm(kraw[h * d:(h + 1) * d], k_norm),
                                  pos) for h in range(nkv)])
        st["V"].append([vraw[h * d:(h + 1) * d] for h in range(nkv)])
        out = []
        group = nh // nkv
        for h in range(nh):
            q = self.rope(self.rmsnorm(qfull[h * 2 * d:h * 2 * d + d], q_norm), pos)
            gate = qfull[h * 2 * d + d:(h + 1) * 2 * d]
            kvh = h // group
            scores = [sum(map(mul, q, st["K"][t][kvh])) / math.sqrt(d)
                      for t in cells]
            mx = max(scores)
            exps = [math.exp(s_ - mx) for s_ in scores]
            denom = sum(exps)
            oh = [sum(exps[n] * st["V"][cells[n]][kvh][j]
                      for n in range(len(cells))) / denom for j in range(d)]
            out.extend(oh[j] * sigmoid(gate[j]) for j in range(d))
        return self.matvec(self.view(p + "attn_output.weight", self.H, nh * d), out)

    def expert_ffn(self, gate_v, up_v, down_v, x):
        g = self.matvec(gate_v, x)
        u = self.matvec(up_v, x)
        return self.matvec(down_v, [silu(g[i]) * u[i] for i in range(len(g))])

    def ffn_layer(self, x, il):
        p = f"blk.{il}."
        if self.E == 0:
            return self.expert_ffn(
                self.view(p + "ffn_gate.weight", self.ffn, self.H),
                self.view(p + "ffn_up.weight", self.ffn, self.H),
                self.view(p + "ffn_down.weight", self.H, self.ffn), x)
        fe = self.fe[il]
        logits = self.matvec(self.view(p + "ffn_gate_inp.weight", self.E, self.H), x)
        order = sorted(range(self.E), key=lambda e: (-logits[e], e))
        sel = order[:self.used]
        exps = [math.exp(logits[e] - max(logits[s_] for s_ in sel)) for e in sel]
        weights = {e: exps[i] / sum(exps) for i, e in enumerate(sel)}
        out = [0.0] * self.H
        for e in sel:
            if p + "ffn_gate_up_exps.weight" in self.w:
                gv = self.view(p + "ffn_gate_up_exps.weight", fe, self.H,
                               row0=e * 2 * fe)
                uv = self.view(p + "ffn_gate_up_exps.weight", fe, self.H,
                               row0=e * 2 * fe + fe)
            else:
                gv = self.view(p + "ffn_gate_exps.weight", fe, self.H,
                               row0=e * fe)
                uv = self.view(p + "ffn_up_exps.weight", fe, self.H,
                               row0=e * fe)
            dv = self.view(p + "ffn_down_exps.weight", self.H, fe, row0=e * self.H)
            y = self.expert_ffn(gv, uv, dv, x)
            for i in range(self.H):
                out[i] += weights[e] * y[i]
        shared = self.expert_ffn(
            self.view(p + "ffn_gate_shexp.weight", self.shexp, self.H),
            self.view(p + "ffn_up_shexp.weight", self.shexp, self.H),
            self.view(p + "ffn_down_shexp.weight", self.H, self.shexp), x)
        gate_w = self.vec(p + "ffn_gate_inp_shexp.weight", self.H)
        sg = sigmoid(sum(map(mul, gate_w, x)))
        return [out[i] + sg * shared[i] for i in range(self.H)]

    def new_state(self):
        layers = []
        for il in range(self.L):
            if self.recurrent[il]:
                conv_dim = 2 * self.nk * self.sd + self.nv * self.sd
                layers.append(dict(
                    conv_window=[[0.0] * conv_dim
                                 for _ in range(self.conv_k - 1)],
                    S=[[[0.0] * self.sd for _ in range(self.sd)]
                       for _ in range(self.nv)]))
            else:
                layers.append(dict(K=[], V=[], idx_raw=[]))
        hist = ((self.ple_conv_k - 1) * self.ple_ngram
                if self.ple_layer >= 0 else 0)
        return dict(pos=0, layers=layers, prev=[],
                    ple_hist=[[0.0] * (self.hc * self.H) for _ in range(hist)])

    def step(self, token, state):
        assert 0 <= token < self.vocab
        emb = self.vec("token_embd.weight", self.H, off=token * self.H)
        res = [list(emb) for _ in range(self.hc)]
        for il in range(self.L):
            p = f"blk.{il}."
            if il == self.ple_layer:
                res = self.ple_apply(res, token, state, il)
            mixed, inject = self.hc_mix(res, self.hc_views(p + "hc_attn_"))
            cur = (self.linear_layer(mixed, il, state["layers"][il])
                   if self.recurrent[il]
                   else self.full_layer(mixed, il, state["layers"][il],
                                        state["pos"]))
            res = self.hc_combine(res, cur, inject)
            mixed, inject = self.hc_mix(res, self.hc_views(p + "hc_ffn_"))
            res = self.hc_combine(res, self.ffn_layer(mixed, il), inject)
        mixed, _ = self.hc_mix(res, self.hc_views("output_hc_"))
        head = "token_embd.weight" if self.tied else "output.weight"
        logits = self.matvec(self.view(head, self.vocab, self.H), mixed)
        state["prev"].append(token)
        state["pos"] += 1
        return logits

    def config_line(self):
        fmt = lambda v: "none" if v is None else str(v)  # noqa: E731
        return (f"config H={self.H} L={self.L} HC={self.hc} LR={self.lr} "
                f"NQ={self.nq} NKV={self.nkv} D={self.d} V={self.vocab} "
                f"E={self.E} K={self.used} FE={','.join(map(str, self.fe))} "
                f"SHEXP={self.shexp} IDXH={self.idx_h} IDXD={self.idx_d} "
                f"TOPK={self.topk} RATIO={self.ratio} PLE={self.ple_layer} "
                f"REC={''.join('1' if r else '0' for r in self.recurrent)} "
                f"tied={str(self.tied).lower()} bos={fmt(self.bos)} "
                f"eos={fmt(self.eos)}")


def main():
    path = sys.argv[1]
    prompt = [int(t) for t in sys.argv[2].split(",")] if len(sys.argv) > 2 \
        else [2, 10, 20, 30]
    gen_count = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    oracle = Oracle(path)
    if oracle.add_bos and oracle.bos is not None and prompt[0] != oracle.bos:
        prompt = [oracle.bos] + prompt
    assert len(prompt) + gen_count <= oracle.context
    print(oracle.config_line())
    state = oracle.new_state()
    generated, checksum, pos, tok = [], 0.0, 0, prompt[0]
    while len(generated) < gen_count:
        logits = oracle.step(tok, state)
        order = sorted(range(oracle.vocab), key=lambda i: (-logits[i], i))
        best, top2 = order[0], logits[order[1]]
        print(f"step {pos} {tok} {best} {logits[best]:.10f} {top2:.10f}")
        weighted = 0.0
        for i in range(oracle.vocab):
            print(f"vals logits {pos} {i} {logits[i]:.10f}")
            weighted += (i + 1) * logits[i]
        checksum += (pos + 1) * weighted
        pos += 1
        if pos >= len(prompt):
            generated.append(best)
            if oracle.eos == best:
                break
            tok = best
        else:
            tok = prompt[pos]
    for i, t in enumerate(generated):
        print(f"gen {i} {t}")
    print(f"checksum {checksum:.10f}")
    print(f"done gen={len(generated)}")


if __name__ == "__main__":
    main()
