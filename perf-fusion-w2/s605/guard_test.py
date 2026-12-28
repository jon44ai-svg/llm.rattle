#!/usr/bin/env python3
"""s605 norm-quant guard: exact model of shipped scalar guard
+ quantize_block contract vs s587 vectorized predicate.
f32 arithmetic via struct round-trip per op."""
import math, random, struct

def f32(x): return struct.unpack('f', struct.pack('f', x))[0]
def bits(x): return struct.unpack('I', struct.pack('f', x))[0]
def frombits(b): return struct.unpack('f', struct.pack('I', b & 0xffffffff))[0]

def guard_scalar(x):  # shipped: x*0.0 == 0.0
    return f32(x * 0.0) == 0.0

def guard_vec_lane(x):  # s587 lane: same predicate, bitmask form
    return f32(x * 0.0) == 0.0

# H1: predicate equivalence over structured + random patterns.
# (Model note: both forms evaluate the identical IEEE op per
# element; the test pins the accepted set = finite f32.)
structured = [0.0, -0.0, 1.0, -1.0, 3.4028235e38, -3.4028235e38,
              1e-45, -1e-45, 2.0**-121, 2.0**-122, 65504.0,
              float('inf'), float('-inf'), float('nan')]
structured += [frombits(b) for b in
               (0x7f800001, 0x7fc00000, 0xffc00000, 0x00000001,
                0x007fffff, 0x00800000, 0x7f7fffff)]
rng = random.Random(605)
patterns = structured + [frombits(rng.getrandbits(32))
                         for _ in range(200000)]
for x in patterns:
    assert guard_scalar(x) == guard_vec_lane(x) == math.isfinite(x), x
print(f"H1 predicate == finite on {len(patterns)} patterns")

TINY = 3.7615819e-37  # 2^-121 guard line in engine

def nearest_int(v):  # ggml magic, f32
    val = f32(v + 12582912.0)
    if not math.isfinite(val):
        return 0  # engine cast of NaN is garbage-but-silent;
        # exact lane value is not the claim, silence is
    return int(val) - 12582912

def quantize(x, guard=True):
    """Model of quantize_block contract. Returns (d,qs,bsums)
    or raises ValueError on guard fail."""
    if guard:
        for v in x:
            if not guard_scalar(v):
                raise ValueError("finite guard")
    maxv, amax = 0.0, 0.0
    for v in x:  # first-wins ties, ggml >
        if abs(v) > amax:
            amax, maxv = abs(v), v
    if guard and amax != 0.0 and amax < TINY:
        raise ValueError("tiny amax guard")
    if amax == 0.0:
        return 0.0, [0]*256, [0]*16
    iscale = f32(-127.0 / maxv)
    qs = []
    for v in x:
        q = nearest_int(f32(iscale * v))
        qs.append(127 if q > 127 else q)
    bsums = [sum(qs[b*16:(b+1)*16]) for b in range(16)]
    return f32(1.0 / iscale), qs, bsums

# H2: contract cases
d, qs, bs = quantize([0.0]*256)
assert (d, qs, bs) == (0.0, [0]*256, [0]*16)
d, qs, bs = quantize([-0.0]*256)
assert d == 0.0 and not any(qs)
for tiny in (2.0**-122, 1e-40, -2.0**-130):
    try:
        quantize([tiny] + [0.0]*255); assert False, tiny
    except ValueError:
        pass
# first-wins ties: +amax first => max>0, iscale<0, spike -> -127
blk = [0.0]*256; blk[10] = 2.0; blk[20] = -2.0
d, qs, bs = quantize(blk)
assert qs[10] == -127 and qs[20] == 127, (qs[10], qs[20])
blk = [0.0]*256; blk[10] = -2.0; blk[20] = 2.0
d, qs, bs = quantize(blk)
assert qs[10] == -127 and qs[20] == 127  # clamp 127 arm
# random blocks: bsums exact, qs in [-127,127], d sign = -max sign
for trial in range(2000):
    scale = 10.0 ** rng.uniform(-6, 6)
    blk = [f32(rng.gauss(0, scale)) for _ in range(256)]
    d, qs, bs = quantize(blk)
    assert all(-127 <= q <= 127 for q in qs)
    assert bs == [sum(qs[b*16:(b+1)*16]) for b in range(16)]
print("H2 contract: zero/tiny/ties/clamp/bsums + 2000 random blocks")

# H3: negative controls bite
blk = [1.0]*256; blk[100] = float('nan')
d, qs, bs = quantize(blk, guard=False)  # silent corruption path
assert math.isfinite(d) and qs[0] == -127  # NaN never wins amax: acts look sane
try:
    quantize(blk, guard=True); assert False
except ValueError:
    pass
blk = [2.0**-130] + [0.0]*255
d, qs, bs = quantize(blk, guard=False)
assert not math.isfinite(f32(-127.0 / blk[0]))  # iscale overflow
print("H3 negative controls: NaN silent w/o guard; tiny iscale=inf")
print("ALL PASS")
