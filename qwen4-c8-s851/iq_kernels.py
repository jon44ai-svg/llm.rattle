#!/usr/bin/env python3
"""C8 (s851) IQ/small-quant dequant + scalar matvec, synthetic gate.

Types a UD-IQ1_S / UD-IQ4_XS-class Qwen4 file can carry that the
candidate (engine-qwen4) currently rejects by name: IQ4_XS (23),
IQ1_S (19), IQ1_M (29), IQ2_XXS (16), IQ3_XXS (18). Layouts/formulas
follow the GGUF/ggml block definitions; grid constants are ggml's
(MIT) in grids.py. Arithmetic is f32-rounded per op to match ggml
dequantize_row_* bitwise (checked against a locally compiled ggml
oracle; known-answer vectors in check_c8.py for CI).
"""
import base64
import struct

import grids

f32 = lambda x: struct.unpack("<f", struct.pack("<f", x))[0]  # noqa: E731
u16 = lambda b, o: struct.unpack_from("<H", b, o)[0]  # noqa: E731
u32 = lambda b, o: struct.unpack_from("<I", b, o)[0]  # noqa: E731
f16 = lambda b, o: struct.unpack("<e", b[o:o + 2])[0]  # noqa: E731

IQ1S_GRID = base64.b64decode(grids.IQ1S_GRID_B64)      # 2048 x 8 i8
IQ2XXS_GRID = base64.b64decode(grids.IQ2XXS_GRID_B64)  # 256 x 8 u8
IQ3XXS_GRID = base64.b64decode(grids.IQ3XXS_GRID_B64)  # 256 x 4 u8
KSIGNS = base64.b64decode(grids.KSIGNS_IQ2XS_B64)      # 128 u8
KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10,
                 1, 13, 25, 38, 53, 69, 89, 113]
IQ1S_DELTA = 0.125

# type_id -> (name, elems/block, bytes/block, dispatched-in-candidate)
REGISTRY = {
    0: ("F32", 1, 4, True), 8: ("Q8_0", 32, 34, True),
    12: ("Q4_K", 256, 144, True), 20: ("IQ4_NL", 32, 18, True),
    30: ("BF16", 1, 2, True),
    16: ("IQ2_XXS", 256, 66, False), 17: ("IQ2_XS", 256, 74, False),
    18: ("IQ3_XXS", 256, 98, False), 19: ("IQ1_S", 256, 50, False),
    21: ("IQ3_S", 256, 110, False), 22: ("IQ2_S", 256, 82, False),
    23: ("IQ4_XS", 256, 136, False), 29: ("IQ1_M", 256, 56, False),
    10: ("Q2_K", 256, 84, False), 13: ("Q5_K", 256, 176, False),
    14: ("Q6_K", 256, 210, False),
}
# Implemented here (synthetic-exact); candidate .rt dispatch is a
# separate, priced step (IQ4_XS table-free, IQ1_S needs the grid).
IMPLEMENTED = {16, 18, 19, 23, 29}


class NamedReject(Exception):
    pass


def _iq4_xs(blk):
    d = f16(blk, 0)
    scales_h = u16(blk, 2)
    scales_l, qs = blk[4:8], blk[8:136]
    out = [0.0] * 256
    for ib in range(8):
        ls = ((scales_l[ib // 2] >> (4 * (ib % 2))) & 0xF) | \
             (((scales_h >> (2 * ib)) & 3) << 4)
        dl = f32(d * (ls - 32))
        for j in range(16):
            out[ib * 32 + j] = f32(dl * KVALUES_IQ4NL[qs[ib * 16 + j] & 0xF])
            out[ib * 32 + j + 16] = f32(dl * KVALUES_IQ4NL[qs[ib * 16 + j] >> 4])
    return out


def _iq1_s(blk):
    d = f16(blk, 0)
    qs, qh = blk[2:34], blk[34:50]
    out = [0.0] * 256
    for ib in range(8):
        q = u16(qh, 2 * ib)
        dl = f32(d * (2 * ((q >> 12) & 7) + 1))
        delta = -IQ1S_DELTA if q & 0x8000 else IQ1S_DELTA
        for l in range(4):
            idx = qs[4 * ib + l] | (((q >> (3 * l)) & 7) << 8)
            for j in range(8):
                g = struct.unpack_from("<b", IQ1S_GRID, idx * 8 + j)[0]
                out[ib * 32 + l * 8 + j] = f32(dl * f32(g + delta))
    return out


def _iq1_m(blk):
    qs, qh, scales = blk[0:32], blk[32:48], blk[48:56]
    sc = [u16(scales, 2 * i) for i in range(4)]
    scale_bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | \
                 ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)
    d = struct.unpack("<e", struct.pack("<H", scale_bits))[0]
    out = [0.0] * 256
    for ib in range(8):
        dl = [f32(d * (2 * ((sc[ib // 2] >> (6 * (ib % 2))) & 7) + 1)),
              f32(d * (2 * ((sc[ib // 2] >> (6 * (ib % 2) + 3)) & 7) + 1))]
        q = qh[2 * ib:2 * ib + 2]
        idx = [qs[4 * ib] | ((q[0] << 8) & 0x700),
               qs[4 * ib + 1] | ((q[0] << 4) & 0x700),
               qs[4 * ib + 2] | ((q[1] << 8) & 0x700),
               qs[4 * ib + 3] | ((q[1] << 4) & 0x700)]
        delta = [-IQ1S_DELTA if q[0] & 0x08 else IQ1S_DELTA,
                 -IQ1S_DELTA if q[0] & 0x80 else IQ1S_DELTA,
                 -IQ1S_DELTA if q[1] & 0x08 else IQ1S_DELTA,
                 -IQ1S_DELTA if q[1] & 0x80 else IQ1S_DELTA]
        for l in range(4):
            for j in range(8):
                g = struct.unpack_from("<b", IQ1S_GRID, idx[l] * 8 + j)[0]
                out[ib * 32 + l * 8 + j] = \
                    f32(dl[l // 2] * f32(g + delta[l]))
    return out


def _iq2_xxs(blk):
    d = f16(blk, 0)
    out = [0.0] * 256
    for ib in range(8):
        aux = blk[2 + 8 * ib:2 + 8 * ib + 8]
        aux1 = u32(aux, 4)
        db = f32(f32(d * f32(0.5 + (aux1 >> 28))) * 0.25)
        for l in range(4):
            signs = KSIGNS[(aux1 >> (7 * l)) & 127]
            for j in range(8):
                g = IQ2XXS_GRID[aux[l] * 8 + j]
                v = f32(db * g)
                out[ib * 32 + l * 8 + j] = -v if signs & (1 << j) else v
    return out


def _iq3_xxs(blk):
    d = f16(blk, 0)
    qs, sas = blk[2:66], blk[66:98]
    out = [0.0] * 256
    for ib in range(8):
        aux = u32(sas, 4 * ib)
        db = f32(f32(d * f32(0.5 + (aux >> 28))) * 0.5)
        for l in range(4):
            signs = KSIGNS[(aux >> (7 * l)) & 127]
            for half in range(2):
                gidx = qs[8 * ib + 2 * l + half]
                for j in range(4):
                    g = IQ3XXS_GRID[gidx * 4 + j]
                    v = f32(db * g)
                    pos = ib * 32 + l * 8 + half * 4 + j
                    out[pos] = -v if signs & (1 << (half * 4 + j)) else v
    return out


_DEQUANT = {23: _iq4_xs, 19: _iq1_s, 29: _iq1_m,
            16: _iq2_xxs, 18: _iq3_xxs}


def dequant_block(type_id, blk):
    if type_id not in REGISTRY:
        raise NamedReject(f"ggml type {type_id} unknown: no dispatch")
    name, elems, nbytes, _ = REGISTRY[type_id]
    if len(blk) != nbytes:
        raise NamedReject(f"{name} block {len(blk)}B != {nbytes}B")
    if type_id not in _DEQUANT:
        raise NamedReject(
            f"tensor ggml type {type_id} ({name}) has no dispatch "
            f"in this candidate")
    return _DEQUANT[type_id](blk)


def dequant_row(type_id, data, cols):
    name, elems, nbytes, _ = REGISTRY.get(
        type_id, (str(type_id), 0, 0, False))
    if cols % elems or len(data) != cols // elems * nbytes:
        raise NamedReject(f"{name} row cols={cols} bytes={len(data)} "
                          f"not a whole number of blocks")
    out = []
    for b in range(cols // elems):
        out.extend(dequant_block(type_id, data[b * nbytes:(b + 1) * nbytes]))
    return out


def matvec(type_id, data, rows, cols, x):
    """Scalar exact matvec: f32 accumulation in column order."""
    name, elems, nbytes, _ = REGISTRY.get(
        type_id, (str(type_id), 0, 0, False))
    row_bytes = cols // elems * nbytes if elems else 0
    if not elems or cols % elems or len(data) != rows * row_bytes \
            or len(x) != cols:
        raise NamedReject(f"{name} matvec shape rows={rows} cols={cols} "
                          f"bytes={len(data)} x={len(x)}")
    y = []
    for r in range(rows):
        w = dequant_row(type_id, data[r * row_bytes:(r + 1) * row_bytes],
                        cols)
        acc = 0.0
        for c in range(cols):
            acc = f32(acc + f32(w[c] * f32(x[c])))
        y.append(acc)
    return y
