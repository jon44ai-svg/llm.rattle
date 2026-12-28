#!/usr/bin/env python3
"""s607 denom guard + reciprocal-rejection evidence.
guard_denom shipped form: denom>0 and denom*0==0."""
import math, random, struct

def f32(x): return struct.unpack('f', struct.pack('f', x))[0]

def guard_denom(d):
    return d > 0.0 and f32(d * 0.0) == 0.0

accept = [1.0, 2.0**-149, 1e-40, 3.4028235e38, 0.5, 128.0]
reject = [0.0, -0.0, -1.0, float('inf'), float('-inf'),
          float('nan')]
for d in accept: assert guard_denom(d), d
for d in reject: assert not guard_denom(d), d
print(f"guard_denom accept {len(accept)} reject {len(reject)}")

# Reciprocal-multiply is NOT bit-equal to division: count.
rng = random.Random(607)
diff = 0; n = 200000
for _ in range(n):
    p = f32(rng.random())          # prob in [0,1)
    denom = f32(1.0 + rng.random() * 127.0)
    a = f32(p / denom)
    b = f32(p * f32(1.0 / denom))
    if struct.pack('f', a) != struct.pack('f', b):
        diff += 1
print(f"reciprocal vs divide bit-diffs {diff}/{n} "
      f"({100.0*diff/n:.2f}%) -> rejected on exactness")
assert diff > 0
print("ALL PASS")
