#!/usr/bin/env python3
"""Reference GGUF v2/v3 (little-endian) parser.

Purpose: executable spec for the planned Rattle loader (see DESIGN.md).
Pure bytes-in / structures-out, every read bounds-checked, every size
computation overflow-checked (Python ints don't overflow, so explicit
u64 caps mirror what the Rattle version must do with checked_* ops).

Not a production loader: metadata values are materialised eagerly
(the Rattle design indexes KV spans and decodes lazily, because
tokenizer arrays hold ~151k strings for Qwen3).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

MAGIC = b"GGUF"
U64_MAX = (1 << 64) - 1
DEFAULT_ALIGNMENT = 32
MAX_DIMS = 4  # ggml GGML_MAX_DIMS

# gguf_metadata_value_type
META_TYPES = {
    0: ("UINT8", "<B"), 1: ("INT8", "<b"), 2: ("UINT16", "<H"),
    3: ("INT16", "<h"), 4: ("UINT32", "<I"), 5: ("INT32", "<i"),
    6: ("FLOAT32", "<f"), 7: ("BOOL", "<B"), 8: ("STRING", None),
    9: ("ARRAY", None), 10: ("UINT64", "<Q"), 11: ("INT64", "<q"),
    12: ("FLOAT64", "<d"),
}

# ggml_type -> (name, block_elems, block_bytes). Only types a Qwen3
# Q4_K_M file plausibly contains plus common neighbours; unknown ids
# are rejected rather than guessed.
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    # IQ/TQ/MX types (s680/s681): geometry as in
    # tools/gguf_header_range.py, needed so real later-Qwen headers
    # (IQ4_XS/IQ4_NL/Q3_K/IQ3_S tensors) parse at format level;
    # arch validators name them kernel-missing, never dispatch them.
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
}


class GgufError(ValueError):
    pass


class Cursor:
    """Bounds-checked little-endian cursor. Invariant: 0 <= pos <= len."""

    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def remaining(self) -> int:
        return len(self.data) - self.pos

    def take(self, n: int, what: str) -> bytes:
        if n < 0 or n > self.remaining():
            raise GgufError(
                f"truncated: need {n} bytes for {what} at {self.pos}, "
                f"have {self.remaining()}")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def unpack(self, fmt: str, what: str):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt), what))[0]

    def u32(self, what: str) -> int:
        return self.unpack("<I", what)

    def u64(self, what: str) -> int:
        return self.unpack("<Q", what)

    def string(self, what: str) -> str:
        n = self.u64(f"{what} length")
        raw = self.take(n, what)  # take() rejects n > remaining
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as e:
            raise GgufError(f"invalid UTF-8 in {what}: {e}") from e


def _checked_mul(a: int, b: int, what: str) -> int:
    if a and b > U64_MAX // a:
        raise GgufError(f"u64 overflow computing {what}")
    return a * b


def _checked_add(a: int, b: int, what: str) -> int:
    if b > U64_MAX - a:
        raise GgufError(f"u64 overflow computing {what}")
    return a + b


def align_up(x: int, alignment: int) -> int:
    return _checked_add(x, alignment - 1, "aligned offset") // alignment * alignment


@dataclass
class TensorInfo:
    name: str
    dims: tuple[int, ...]      # ggml ne[], innermost (contiguous) first
    type_id: int
    offset: int                 # relative to tensor-data start
    byte_size: int = 0
    abs_offset: int = 0         # filled in once data start is known

    @property
    def type_name(self) -> str:
        return GGML_TYPES[self.type_id][0]

    @property
    def n_elems(self) -> int:
        n = 1
        for d in self.dims:
            n = _checked_mul(n, d, f"elem count of {self.name}")
        return n


def tensor_byte_size(name: str, dims: tuple[int, ...], type_id: int) -> int:
    if type_id not in GGML_TYPES:
        raise GgufError(f"tensor {name!r}: unknown ggml type id {type_id}")
    _, block_elems, block_bytes = GGML_TYPES[type_id]
    if not dims or any(d == 0 for d in dims):
        raise GgufError(f"tensor {name!r}: zero/empty dims {dims}")
    if dims[0] % block_elems:
        raise GgufError(
            f"tensor {name!r}: ne[0]={dims[0]} not divisible by "
            f"block size {block_elems} of {GGML_TYPES[type_id][0]}")
    size = (dims[0] // block_elems) * block_bytes
    for d in dims[1:]:
        size = _checked_mul(size, d, f"byte size of {name}")
    return size


@dataclass
class GgufFile:
    version: int
    metadata: dict[str, object]
    tensors: list[TensorInfo]
    alignment: int
    data_start: int             # absolute offset of tensor data section
    _data: bytes = field(repr=False, default=b"")

    def tensor_bytes(self, t: TensorInfo) -> bytes:
        return self._data[t.abs_offset:t.abs_offset + t.byte_size]

    def by_name(self, name: str) -> TensorInfo:
        for t in self.tensors:
            if t.name == name:
                return t
        raise KeyError(name)


def _meta_value(cur: Cursor, type_id: int, what: str):
    if type_id not in META_TYPES:
        raise GgufError(f"{what}: unknown metadata type id {type_id}")
    name, fmt = META_TYPES[type_id]
    if name == "STRING":
        return cur.string(what)
    if name == "ARRAY":
        elem_id = cur.u32(f"{what} array elem type")
        if elem_id not in META_TYPES or META_TYPES[elem_id][0] == "ARRAY":
            raise GgufError(f"{what}: bad array elem type id {elem_id}")
        count = cur.u64(f"{what} array length")
        # Each element costs >= 1 byte (strings >= 8): reject counts
        # that cannot fit before allocating anything.
        min_elem = 8 if META_TYPES[elem_id][0] == "STRING" else struct.calcsize(META_TYPES[elem_id][1])
        if count > cur.remaining() // min_elem:
            raise GgufError(f"{what}: array length {count} exceeds remaining bytes")
        return [_meta_value(cur, elem_id, f"{what}[{i}]") for i in range(count)]
    value = cur.unpack(fmt, what)
    if name == "BOOL" and value not in (0, 1):
        raise GgufError(f"{what}: BOOL byte {value} not 0/1")
    return bool(value) if name == "BOOL" else value


def parse(data: bytes, file_size: int | None = None) -> GgufFile:
    """Parse GGUF bytes. With file_size set, `data` may be only the
    header prefix of a file of that size (s680/s681 metadata fences:
    tensor spans are checked against file_size, weights never read);
    without it, data must be the whole file (original contract)."""
    cur = Cursor(data)
    magic = cur.take(4, "magic")
    if magic != MAGIC:
        raise GgufError(f"bad magic {magic!r} (big-endian GGUF not supported)")
    version = cur.u32("version")
    if version not in (2, 3):
        raise GgufError(f"unsupported GGUF version {version} (v1 uses u32 counts)")
    tensor_count = cur.u64("tensor_count")
    kv_count = cur.u64("metadata_kv_count")
    # Minimum encoded sizes: KV >= 8(len)+0+4(type)+1(value); tensor
    # info >= 8+0+4(n_dims)+4(type)+8(offset). Reject absurd counts
    # up front so allocation is bounded by input size.
    if kv_count > cur.remaining() // 13:
        raise GgufError(f"metadata_kv_count {kv_count} exceeds remaining bytes")
    if tensor_count > cur.remaining() // 24:
        raise GgufError(f"tensor_count {tensor_count} exceeds remaining bytes")

    metadata: dict[str, object] = {}
    for i in range(kv_count):
        key = cur.string(f"metadata key {i}")
        if key in metadata:
            raise GgufError(f"duplicate metadata key {key!r}")
        type_id = cur.u32(f"type of {key!r}")
        metadata[key] = _meta_value(cur, type_id, f"value of {key!r}")

    alignment = metadata.get("general.alignment", DEFAULT_ALIGNMENT)
    if (not isinstance(alignment, int) or isinstance(alignment, bool)
            or alignment < 1 or alignment & (alignment - 1)):
        raise GgufError(f"general.alignment {alignment!r} not a power of two")

    tensors: list[TensorInfo] = []
    seen: set[str] = set()
    for i in range(tensor_count):
        name = cur.string(f"tensor {i} name")
        if name in seen:
            raise GgufError(f"duplicate tensor name {name!r}")
        seen.add(name)
        n_dims = cur.u32(f"n_dims of {name!r}")
        if n_dims > MAX_DIMS:
            raise GgufError(f"tensor {name!r}: n_dims {n_dims} > {MAX_DIMS}")
        dims = tuple(cur.u64(f"dim of {name!r}") for _ in range(n_dims))
        type_id = cur.u32(f"type of {name!r}")
        offset = cur.u64(f"offset of {name!r}")
        if offset % alignment:
            raise GgufError(
                f"tensor {name!r}: offset {offset} not {alignment}-aligned")
        tensors.append(TensorInfo(name, dims, type_id, offset,
                                  byte_size=tensor_byte_size(name, dims, type_id)))

    data_start = align_up(cur.pos, alignment)
    total = len(data) if file_size is None else file_size
    if data_start > total:
        raise GgufError("tensor data start beyond end of file")

    spans = []
    for t in tensors:
        t.abs_offset = _checked_add(data_start, t.offset, f"abs offset of {t.name}")
        end = _checked_add(t.abs_offset, t.byte_size, f"end of {t.name}")
        if end > total:
            raise GgufError(
                f"tensor {t.name!r} [{t.abs_offset},{end}) beyond file size {total}")
        spans.append((t.abs_offset, end, t.name))
    spans.sort()
    for (a0, a1, an), (b0, _b1, bn) in zip(spans, spans[1:]):
        if b0 < a1:
            raise GgufError(f"tensors {an!r} and {bn!r} overlap")

    return GgufFile(version, metadata, tensors, alignment, data_start, data)


def parse_file(path: str) -> GgufFile:
    with open(path, "rb") as f:
        return parse(f.read())


if __name__ == "__main__":
    import sys
    g = parse_file(sys.argv[1])
    print(f"GGUF v{g.version} alignment={g.alignment} data_start={g.data_start}")
    for k, v in g.metadata.items():
        shown = f"<{len(v)} items>" if isinstance(v, list) else repr(v)
        print(f"  {k} = {shown}")
    for t in g.tensors:
        print(f"  {t.name} {t.type_name} dims={t.dims} "
              f"off={t.abs_offset} bytes={t.byte_size}")
