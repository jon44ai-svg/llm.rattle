#!/usr/bin/env python3
"""C8 (s851) qwen35 metadata/loader validator + synthetic fixture.

No download: fixture is a GGUF header (magic/version/kv/tensor-info)
built here at Qwen3.5-0.8B scale (24 layers = 18 linear-attention
(ssm_*) + 6 full-attention, per plan/memory). Validator is the
loader contract a real qwen35 file must pass before any trunk code
runs: arch dispatch table, layer pattern, ssm keys, named rejects
(nextn/MTP, undispatched tensor types e.g. Q6_K output at 27B).
"""
import struct

from iq_kernels import REGISTRY, NamedReject

# arch -> (trunk kind, gate) multi-model registry (plan C8)
ARCH_REGISTRY = {
    "qwen4exp": ("qwen4 trunk (40L delta-net+QSA)", "Paris PASS"),
    "qwen35": ("hybrid linear/full (ssm_*)", "synthetic only, "
               "real file Jon-manifest-gated"),
    "qwen3": ("dense shipped/candidate", "shipped"),
}

GGUF_TYPES = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32",
              5: "i32", 6: "f32", 7: "bool", 8: "str", 9: "arr",
              10: "u64", 11: "i64", 12: "f64"}


def _str(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def build_fixture(layers=24, full_every=4, hidden=1024, vocab=248320,
                  arch="qwen35", output_type=8, drop_ssm=False,
                  nextn=0):
    """Synthetic GGUF header bytes (no tensor data)."""
    kv = [("general.architecture", 8, arch),
          ("qwen35.block_count", 4, layers + nextn),
          ("qwen35.embedding_length", 4, hidden),
          ("qwen35.context_length", 4, 262144),
          ("qwen35.attention.head_count", 4, 8),
          ("qwen35.attention.head_count_kv", 4, 2),
          ("qwen35.ssm.state_size", 4, 128),
          ("qwen35.ssm.group_count", 4, 8),
          ("qwen35.ssm.time_step_rank", 4, 16),
          ("qwen35.ssm.inner_size", 4, 2048)]
    if nextn:
        kv.append(("qwen35.nextn_predict_layers", 4, nextn))
    tensors = [("token_embd.weight", [hidden, vocab], 12),
               ("output.weight", [hidden, vocab], output_type),
               ("output_norm.weight", [hidden], 0)]
    for i in range(layers):
        if (i + 1) % full_every == 0:
            tensors += [(f"blk.{i}.attn_q.weight", [hidden, hidden], 12),
                        (f"blk.{i}.attn_k.weight", [hidden, 256], 12),
                        (f"blk.{i}.attn_v.weight", [hidden, 256], 12)]
        elif not drop_ssm:
            tensors += [(f"blk.{i}.ssm_in.weight", [hidden, 2048], 12),
                        (f"blk.{i}.ssm_out.weight", [2048, hidden], 12),
                        (f"blk.{i}.ssm_dt.bias", [16], 0)]
        tensors.append((f"blk.{i}.ffn_down.weight", [hidden, 4096], 12))
    out = [b"GGUF", struct.pack("<IQQ", 3, len(tensors), len(kv))]
    for k, t, v in kv:
        out.append(_str(k) + struct.pack("<I", t))
        out.append(_str(v) if t == 8 else struct.pack("<I", v))
    for name, dims, tid in tensors:
        out.append(_str(name) + struct.pack("<I", len(dims)))
        out.append(b"".join(struct.pack("<Q", d) for d in dims))
        out.append(struct.pack("<IQ", tid, 0))
    return b"".join(out)


class _Cur:
    def __init__(self, b):
        self.b, self.p = b, 0

    def take(self, n):
        if self.p + n > len(self.b):
            raise NamedReject("qwen35 fixture truncated header")
        r, self.p = self.b[self.p:self.p + n], self.p + n
        return r

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode()


def parse_header(data):
    c = _Cur(data)
    if c.take(4) != b"GGUF":
        raise NamedReject("not GGUF (bad magic)")
    version, n_tensors, n_kv = c.u32(), c.u64(), c.u64()
    if version != 3:
        raise NamedReject(f"GGUF version {version} unsupported (want 3)")
    kv = {}
    for _ in range(n_kv):
        k, t = c.string(), c.u32()
        if t == 8:
            kv[k] = c.string()
        elif t == 4:
            kv[k] = c.u32()
        elif t == 6:
            kv[k] = struct.unpack("<f", c.take(4))[0]
        else:
            raise NamedReject(f"kv {k} type {GGUF_TYPES.get(t, t)} "
                              f"unsupported in validator")
    tensors = []
    for _ in range(n_tensors):
        name = c.string()
        dims = [c.u64() for _ in range(c.u32())]
        tid, _off = c.u32(), c.u64()
        tensors.append((name, dims, tid))
    return kv, tensors


def validate_qwen35(data):
    kv, tensors = parse_header(data)
    arch = kv.get("general.architecture")
    if arch not in ARCH_REGISTRY:
        raise NamedReject(f"arch {arch!r} not in registry "
                          f"{sorted(ARCH_REGISTRY)}")
    if arch != "qwen35":
        raise NamedReject(f"arch {arch} routes to "
                          f"{ARCH_REGISTRY[arch][0]}, not qwen35 validator")
    if kv.get("qwen35.nextn_predict_layers"):
        raise NamedReject("nextn/MTP layers present: reject by name "
                          "(candidate has no MTP dispatch)")
    layers = kv.get("qwen35.block_count")
    hidden = kv.get("qwen35.embedding_length")
    for key in ("qwen35.ssm.state_size", "qwen35.ssm.group_count",
                "qwen35.ssm.time_step_rank", "qwen35.ssm.inner_size",
                "qwen35.context_length"):
        if key not in kv:
            raise NamedReject(f"missing metadata {key}")
    names = {n for n, _, _ in tensors}
    linear = full = 0
    for i in range(layers):
        has_ssm = f"blk.{i}.ssm_in.weight" in names
        has_attn = f"blk.{i}.attn_q.weight" in names
        if has_ssm == has_attn:
            raise NamedReject(
                f"blk.{i} must be exactly one of linear(ssm_*)/full"
                f"(attn_*), got ssm={has_ssm} attn={has_attn}")
        linear, full = linear + has_ssm, full + has_attn
    for name, dims, tid in tensors:
        if tid not in REGISTRY:
            raise NamedReject(f"{name}: ggml type {tid} unknown")
        tname, elems, _nb, dispatched = REGISTRY[tid]
        if not dispatched and tid not in (16, 18, 19, 23, 29):
            raise NamedReject(
                f"{name}: ggml type {tid} ({tname}) has no dispatch "
                f"in this candidate")
        if dims and dims[0] % elems:
            raise NamedReject(f"{name}: dim0 {dims[0]} not multiple "
                              f"of {tname} block {elems}")
    return {"arch": arch, "layers": layers, "linear": linear,
            "full": full, "hidden": hidden,
            "ctx": kv["qwen35.context_length"],
            "tensors": len(tensors)}
