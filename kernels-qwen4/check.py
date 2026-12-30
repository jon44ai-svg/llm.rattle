#!/usr/bin/env python3
"""kernels-qwen4 (s724) standalone check: builds probe with
-ffp-contract=off, feeds deterministic synthetic vectors from
oracle.py (f64 reference), verifies exactness + named rejections.
Run: python3 kernels-qwen4/check.py"""
import math
import os
import struct
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle as O

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS, COLS, TOKENS = 512, 2048, 32
fails = []
checks = 0


def check(name, ok, detail=""):
    global checks
    checks += 1
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


def rd(d, name, fmt):
    with open(os.path.join(d, name), 'rb') as f:
        data = f.read()
    return list(struct.unpack(f'<{len(data)//struct.calcsize(fmt)}{fmt}', data))


def bits_eq_f32(got, want_f64):
    """got f32 list vs oracle f64 list rounded to f32, bit compare."""
    bad = 0
    for g, w in zip(got, want_f64):
        if struct.pack('<f', g) != struct.pack('<f', O.f32(w)):
            bad += 1
    return bad


def err_stats(got, want):
    max_abs = max(abs(g - w) for g, w in zip(got, want))
    scale = max(abs(w) for w in want) or 1.0
    rms = math.sqrt(sum((g - w) ** 2 for g, w in zip(got, want)) / len(want))
    rms_w = math.sqrt(sum(w * w for w in want) / len(want)) or 1.0
    return max_abs, max_abs / scale, rms / rms_w


def main():
    rng = O.LCG(0x724)
    q8_blocks = O.gen_q8_blocks(rng, 8192)
    q8_w = O.gen_q8_blocks(rng, ROWS * COLS // 32)
    x = O.gen_x(rng, COLS)
    xT = [O.gen_x(rng, COLS) for _ in range(TOKENS)]
    bf16_w = O.gen_bf16(rng, ROWS * COLS)
    # bf16 edges: +0, -0, 1.0, -2.5, +inf, -inf, qNaN payload, subnormal-ish
    bf16_edge = [0x0000, 0x8000, 0x3F80, 0xC020, 0x7F80, 0xFF80, 0x7FC1, 0x0001]
    iq4_blocks = O.gen_iq4_blocks(rng, 8192, cover_codebook=True)
    iq4_table = O.gen_iq4_blocks(rng, 1024 * 4)
    idx = [rng.next() % 1024 for _ in range(256)]
    idx[1] = idx[0]          # repeated index
    idx[2] = 1023            # last row
    idx[3] = 0               # first row

    with tempfile.TemporaryDirectory() as d:
        def wr(name, data):
            with open(os.path.join(d, name), 'wb') as f:
                f.write(data)
        wr('q8_blocks.bin', q8_blocks)
        wr('q8_w.bin', q8_w)
        wr('x.bin', struct.pack(f'<{COLS}f', *x))
        wr('xT.bin', struct.pack(f'<{TOKENS*COLS}f',
                                 *[v for row in xT for v in row]))
        wr('bf16_w.bin', struct.pack(f'<{len(bf16_w)}H', *bf16_w))
        wr('bf16_edge.bin', struct.pack('<8H', *bf16_edge))
        wr('iq4_blocks.bin', iq4_blocks)
        wr('iq4_table.bin', iq4_table)
        wr('iq4_idx.bin', struct.pack('<256q', *idx))

        probe = os.path.join(d, 'probe')
        subprocess.run(['gcc', '-O2', '-ffp-contract=off', '-Wall', '-Wextra',
                        '-o', probe, os.path.join(HERE, 'probe.c'),
                        os.path.join(HERE, 'kq4.c'), '-lm'],
                       check=True)
        out = subprocess.run([probe, d], check=True,
                             capture_output=True, text=True).stdout
        print(out, end='')

        # --- dequant bit-identical ---
        got = rd(d, 'q8_deq.bin', 'f')
        bad = bits_eq_f32(got, O.q8_dequant(q8_blocks))
        check('q8_dequant_bit_identical', bad == 0,
              f'{len(got)-bad}/{len(got)} elem')
        got = rd(d, 'iq4_deq.bin', 'f')
        bad = bits_eq_f32(got, O.iq4_dequant(iq4_blocks))
        check('iq4_dequant_bit_identical', bad == 0,
              f'{len(got)-bad}/{len(got)} elem (all 16 codebook values, both nibbles)')
        got_bits = rd(d, 'bf16_edge_out.bin', 'I')
        want_bits = [v << 16 for v in bf16_edge]
        check('bf16_dequant_bit_identical', got_bits == want_bits,
              f'{sum(g==w for g,w in zip(got_bits,want_bits))}/8 edges incl inf/NaN payload')

        # --- Q8_0 matvec vs f64 oracle ---
        w_rows = O.q8_rows(q8_w, ROWS, COLS)
        y_ref = O.matvec_f64(w_rows, x)
        y_f32 = rd(d, 'q8_y_f32.bin', 'f')
        ma, mr, _ = err_stats(y_f32, y_ref)
        check('q8_matvec_f32_vs_f64', mr < 1e-4,
              f'max_abs={ma:.3e} max_rel={mr:.3e} shape={ROWS}x{COLS}')
        y_q8s = rd(d, 'q8_y_q8_scalar.bin', 'f')
        y_q8a = rd(d, 'q8_y_q8_avx2.bin', 'f')
        check('q8_matvec_q8_scalar_eq_avx2_bitwise',
              struct.pack(f'<{ROWS}f', *y_q8s) == struct.pack(f'<{ROWS}f', *y_q8a))
        _, _, rms_rel = err_stats(y_q8a, y_f32)
        check('q8_matvec_q8_rms_rel_vs_f32', rms_rel < 0.01,
              f'rms_rel={rms_rel:.5f}')
        # exact epilogue check: rebuild y from probe q/d_a in f64
        q = rd(d, 'q8_q.bin', 'b')
        da = rd(d, 'q8_da.bin', 'f')
        nb = COLS // 32
        y_exact = []
        for r in range(ROWS):
            acc = 0.0
            for b in range(nb):
                blk = q8_w[(r * nb + b) * 34:(r * nb + b + 1) * 34]
                d_w = O.f16_val(struct.unpack('<H', blk[:2])[0])
                s = sum(struct.unpack('<b', bytes([c]))[0] * q[b * 32 + i]
                        for i, c in enumerate(blk[2:]))
                acc += (d_w * da[b]) * s
            y_exact.append(acc)
        ma, mr, _ = err_stats(y_q8a, y_exact)
        check('q8_matvec_q8_vs_exact_epilogue_f64', mr < 1e-5,
              f'max_abs={ma:.3e} max_rel={mr:.3e}')

        # --- Q8_0 matmat bitwise vs per-token matvec ---
        mm_a = open(os.path.join(d, 'q8_y_matmat_avx2.bin'), 'rb').read()
        mm_s = open(os.path.join(d, 'q8_y_matmat_scalar.bin'), 'rb').read()
        mv = open(os.path.join(d, 'q8_y_matvec_ref.bin'), 'rb').read()
        check('q8_matmat_avx2_bitwise_vs_matvec', mm_a == mv,
              f'T={TOKENS} {ROWS}x{COLS} {TOKENS*ROWS} outputs')
        check('q8_matmat_scalar_bitwise_vs_matvec', mm_s == mv)
        t5 = open(os.path.join(d, 'q8_y_matmat_t5.bin'), 'rb').read()
        check('q8_matmat_t5_tail_bitwise', t5 == mv[:5 * ROWS * 4])

        # corner S = -520192 exactly, d=d_a=1
        want_corner = struct.pack('<f', -520192.0).hex()
        # probe prints %08x of the u32 bits (little-endian value)
        want_hex = f"{struct.unpack('<I', struct.pack('<f', -520192.0))[0]:08x}"
        check('corner_qs-128_q127_exact',
              f'corner_scalar {want_hex}' in out and
              f'corner_avx2 {want_hex}' in out,
              f'y=-520192 bits={want_hex} (pack {want_corner})')

        # --- BF16 matvec vs f64 oracle ---
        y_bref = O.matvec_f64(O.bf16_rows(bf16_w, ROWS, COLS), x)
        for name in ('bf16_y_scalar.bin', 'bf16_y_avx2.bin'):
            got = rd(d, name, 'f')
            ma, mr, _ = err_stats(got, y_bref)
            check(f'{name}_vs_f64', mr < 1e-4,
                  f'max_abs={ma:.3e} max_rel={mr:.3e} shape={ROWS}x{COLS}')

        # --- IQ4_NL gather bitwise vs oracle rows ---
        got = rd(d, 'iq4_gather.bin', 'f')
        want = []
        for i in idx:
            want += O.iq4_dequant(iq4_table[i * 72:(i + 1) * 72])
        bad = bits_eq_f32(got, want)
        check('iq4_gather_bit_identical', bad == 0,
              f'{len(got)-bad}/{len(got)} elem, 256 rows x 128 (repeats incl)')

        # --- dispatch equivalence ---
        check('dispatch_q8_eq_direct',
              open(os.path.join(d, 'q8_y_dispatch.bin'), 'rb').read() ==
              struct.pack(f'<{ROWS}f', *y_f32))
        check('dispatch_bf16_eq_avx2',
              open(os.path.join(d, 'bf16_y_dispatch.bin'), 'rb').read() ==
              open(os.path.join(d, 'bf16_y_avx2.bin'), 'rb').read())

        # --- named rejections ---
        for token in ('reject_dispatch_iq4 KQ4_ERR_UNSUPPORTED',
                      'reject_dispatch_unknown KQ4_ERR_TYPE',
                      'reject_q8_cols1000 KQ4_ERR_SHAPE',
                      'reject_bf16_cols0 KQ4_ERR_SHAPE',
                      'reject_null KQ4_ERR_NULL',
                      'reject_matmat_tokens0 KQ4_ERR_SHAPE',
                      'reject_gather_oob KQ4_ERR_INDEX untouched=1',
                      'reject_gather_neg KQ4_ERR_INDEX',
                      'reject_gather_cols100 KQ4_ERR_SHAPE'):
            check(f'named_reject[{token}]', token in out)

    print(f'\n{checks - len(fails)}/{checks} checks passed')
    if fails:
        print('FAIL:', ', '.join(fails))
        return 1
    print('PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
