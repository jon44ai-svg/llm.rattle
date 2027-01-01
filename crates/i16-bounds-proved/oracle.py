#!/usr/bin/env python3
"""Independent exact oracle for i16-bounds-proved (s628).

--selftest: tight witnesses for every bound, both fences
(unsplit Q4 60960, q=-128 Q6 centered 32768), exhaustive pair
bounds over the full AllU4/AllU6 x AllQ8 element ranges, and
saturating-i16 (vpmaddubsw) agreement: saturation is identity
exactly under the contract ranges and not outside them.
--check: read harness stdout on stdin, expect the ok line.
"""
import itertools
import sys

I16 = (-32768, 32767)


def sat16(x):
    return max(I16[0], min(I16[1], x))


def selftest():
    # Tight witnesses (README table): each bound is attained.
    assert 15 * 127 + 15 * 127 == 3810
    assert 63 * 127 + 63 * 127 == 16002
    assert 16 * 127 == 2032
    assert 16 * 15 * 127 == 30480
    assert 8 * (0 - 32) * -127 == 32512
    for b in (3810, 16002, 2032, 30480, 32512):
        assert I16[0] <= -b and b <= I16[1]
    # Fences: the forms the contracts exclude really overflow.
    assert 32 * 15 * 127 == 60960 > I16[1]          # unsplit Q4 (s181)
    assert 8 * 32 * 128 == 32768 > I16[1]           # q=-128 Q6c (s588)
    assert 8 * 32 * 127 == 32512 <= I16[1]          # AllQ8 saves it
    # Exhaustive pair bounds + saturation identity under contract.
    for umax, bound in ((15, 3810), (63, 16002)):
        terms = [u * q for u in range(umax + 1)
                 for q in range(-127, 128)]
        assert max(terms) == umax * 127 and min(terms) == -umax * 127
        for a, b in itertools.product(
                (min(terms), max(terms)), repeat=2):
            assert abs(a + b) <= bound and sat16(a + b) == a + b
    # Outside contract saturation bites: u=255, q=127 pair.
    assert sat16(255 * 127 + 255 * 127) == 32767 != 255 * 127 * 2
    # Accumulator extremes over element ranges (termwise tight).
    assert max(abs((u - 32) * q) for u in range(64)
               for q in (-127, 127)) == 32 * 127
    assert max(abs(u * q) for u in range(16)
               for q in (-127, 127)) == 15 * 127
    print("oracle selftest ok: bounds 3810/16002/2032/30480/32512 "
          "tight, fences 60960/32768 overflow, saturation identity "
          "under AllU4/AllU6 x AllQ8")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--check" in sys.argv:
        out = sys.stdin.read()
        assert "i16 bounds ok" in out, out
        print("oracle check ok")
    else:
        sys.exit("usage: oracle.py --selftest | --check < stdout")
