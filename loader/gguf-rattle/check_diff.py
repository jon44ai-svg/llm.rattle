#!/usr/bin/env python3
"""Diff gguf_parse (Rattle) output against the Python reference parser.

Values, dims, sizes and offsets come from ../gguf/gguf_ref.py parse().
gguf_ref materialises metadata and discards type ids, so the type
column (and array elem type) comes from a minimal independent walker
over the raw header below; key order is cross-checked between the two.
Floats render as bits on both sides (Rattle f32 Display != Python repr).

Also checks rejection parity on corrupt variants from
../gguf/test_gguf_ref.py build(), a zero-tensor file, and the one
deliberate divergence (alignment > 4096: Python accepts, Rattle
rejects per DESIGN.md section 4).

Run: python3 check_diff.py [path-to-synthetic.gguf]   (exit 0 = pass)
Build first: ./build.sh
"""
import difflib
import struct
import subprocess
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../gguf")
from gguf_ref import META_TYPES, GgufError, parse  # noqa: E402
import test_gguf_ref  # noqa: E402

HERE = __file__.rsplit("/", 1)[0]
BIN = HERE + "/gguf_parse"
SYNTHETIC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/synthetic-qwen3-q4km.gguf"


def walk_types(data: bytes):
    """[(key, type_id, array_elem_id|None)] by skipping encoded values."""
    pos = 24  # magic + version + tensor_count + kv_count
    kv_count = struct.unpack_from("<Q", data, 16)[0]

    def string(p):
        n = struct.unpack_from("<Q", data, p)[0]
        return data[p + 8:p + 8 + n].decode(), p + 8 + n

    def skip(p, type_id):
        name, fmt = META_TYPES[type_id]
        if name == "STRING":
            return string(p)[1]
        if name == "ARRAY":
            elem = struct.unpack_from("<I", data, p)[0]
            count = struct.unpack_from("<Q", data, p + 4)[0]
            p += 12
            for _ in range(count):
                p = skip(p, elem)
            return p
        return p + struct.calcsize(fmt)

    out = []
    for _ in range(kv_count):
        key, pos = string(pos)
        type_id = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        elem = (struct.unpack_from("<I", data, pos)[0]
                if META_TYPES[type_id][0] == "ARRAY" else None)
        pos = skip(pos, type_id)
        out.append((key, type_id, elem))
    return out


def canonical(data: bytes) -> str:
    g = parse(data)
    types = walk_types(data)
    assert [k for k, _, _ in types] == list(g.metadata), "key order mismatch"
    lines = [f"GGUF v{g.version} alignment={g.alignment} "
             f"data_start={g.data_start} kv_count={len(g.metadata)} "
             f"tensor_count={len(g.tensors)}"]
    for (key, type_id, elem), value in zip(types, g.metadata.values()):
        tname = META_TYPES[type_id][0]
        if tname == "ARRAY":
            shown = f"<{len(value)} items elem={META_TYPES[elem][0]}>"
        elif tname == "FLOAT32":
            shown = f"f32bits={struct.unpack('<I', struct.pack('<f', value))[0]:08x}"
        elif tname == "FLOAT64":
            shown = f"f64bits={struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"
        elif tname == "BOOL":
            shown = "true" if value else "false"
        else:
            shown = str(value)
        lines.append(f"kv {key} {tname} {shown}")
    for t in g.tensors:
        dims = ",".join(str(d) for d in t.dims)
        lines.append(f"tensor {t.name} {t.type_name} dims=({dims}) "
                     f"off={t.abs_offset} bytes={t.byte_size}")
    return "\n".join(lines) + "\n"


def run_rattle(path: str):
    r = subprocess.run([BIN, path], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def diff_case(label: str, data: bytes, path: str):
    with open(path, "wb") as f:
        f.write(data)
    expected = canonical(data)
    code, out, err = run_rattle(path)
    assert code == 0, f"{label}: rattle exit {code}: {err}"
    if out != expected:
        print("".join(difflib.unified_diff(
            expected.splitlines(True), out.splitlines(True),
            "python gguf_ref", "rattle gguf_parse")))
        raise AssertionError(f"{label}: output diff")
    print(f"  ok diff {label}: {len(expected.splitlines())} lines identical")


def reject_case(label: str, data: bytes):
    path = f"/tmp/gguf-rattle-{label}.gguf"
    with open(path, "wb") as f:
        f.write(data)
    try:
        parse(data)
        py = "accepted"
    except GgufError as e:
        py = f"rejected ({e})"
    code, out, err = run_rattle(path)
    assert py.startswith("rejected"), f"{label}: python {py}, expected reject"
    assert code != 0 and err.startswith("error: "), \
        f"{label}: rattle exit {code} stderr={err!r}"
    print(f"  ok reject {label}: python {py}; rattle exit {code} {err.strip()}")


def main():
    try:
        data = open(SYNTHETIC, "rb").read()
    except FileNotFoundError:
        print(f"{SYNTHETIC} missing, rebuilding via test_gguf_ref.build()")
        data = test_gguf_ref.build()
    print(f"synthetic: {SYNTHETIC} {len(data)} bytes")
    diff_case("synthetic", data, SYNTHETIC)
    diff_case("alignment16", test_gguf_ref.build(alignment=16),
              "/tmp/gguf-rattle-align16.gguf")
    diff_case("zero-tensor", b"GGUF" + struct.pack("<IQQ", 3, 0, 0) + b"\x00" * 8,
              "/tmp/gguf-rattle-empty.gguf")

    for label in ("magic", "version", "kv_count", "tensor_count", "truncate"):
        reject_case(label, test_gguf_ref.build(corrupt=label))
    reject_case("empty", b"")
    reject_case("header-only", b"GGUF")
    bad = bytearray(test_gguf_ref.build())
    reject_case("truncate-1", bytes(bad[:-1]))

    # Deliberate divergence (DESIGN section 4): alignment cap 4096.
    big = test_gguf_ref.build(alignment=8192)
    parse(big)  # Python accepts
    with open("/tmp/gguf-rattle-align8192.gguf", "wb") as f:
        f.write(big)
    code, _, err = run_rattle("/tmp/gguf-rattle-align8192.gguf")
    assert code != 0, "alignment=8192: rattle should reject (cap 4096)"
    print(f"  ok divergence alignment=8192: python accepts, "
          f"rattle rejects ({err.strip()})")
    print("ALL DIFF CHECKS PASS")


if __name__ == "__main__":
    main()
