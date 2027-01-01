
"""All 65536 f16 patterns: shipped kv16_load bits vs cheap-guard vs guardless.
Finite-trick float multiply modelled in exact integer/float arithmetic:
finite_bits_pre = sign<<16 | mag<<13 as f32, times 2^112 (exact unless
subnormal intermediate flushed; engine sets no FTZ, s277 note)."""
import struct
def f32(bits): return struct.unpack('<f', struct.pack('<I', bits & 0xffffffff))[0]
def bits(x): return struct.unpack('<I', struct.pack('<f', x))[0]
diff_cheap = diff_guardless = 0
for h in range(65536):
    sign = (h & 0x8000) << 16
    mag = (h & 0x7fff) << 13
    finite = f32(sign | mag) * (2.0 ** 112)
    fb = bits(finite)
    special = sign | 0x7f800000 | ((h & 0x03ff) << 13)
    shipped = special if (h & 0x7c00) == 0x7c00 else fb
    cheap = fb + (0x38000000 if (h & 0x7c00) == 0x7c00 else 0)
    diff_cheap += cheap != shipped
    diff_guardless += fb != shipped
print(f"patterns=65536 cheap_guard_diff={diff_cheap} guardless_diff={diff_guardless}")
assert diff_cheap == 0 and diff_guardless == 2048
print("H0 exhaustive PASS: cheap guard bitwise == shipped (incl NaN payload); guardless differs exactly exp=31 (2048)")
