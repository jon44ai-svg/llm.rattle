#!/usr/bin/env python3
"""s715 candidate transform: shipped engine-v20-residue
engine.rt -> attn FMA dot+V + s607 denom-fuse bundle.
Anchor-asserted; refuses already-transformed input.
Usage: transform.py <in engine.rt> <out engine.rt>
Hypotheses: README.md (written before any build/run).

Denom-fuse is exact (same f32 division, guard kept).
FMA mul_add changes attn bits by construction
(single rounding); scalar exact-order dot and
--attn exact scalar attn untouched.
"""
import re
import sys

src = open(sys.argv[1]).read()
assert "mul_add" not in src, "already transformed?"
assert "StdFloat" not in src, "already transformed?"

# ---- StdFloat import for Simd::mul_add ----
anchor = "use std::simd::prelude::*;\n"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "use core::simd::StdFloat;\n")

# ---- s607 denom-fuse: delete probs/=denom passes ----
pat_single = re.compile(
    r"(?P<i>[ ]*)s = 0;\n"
    r"(?P=i)while s <= pos \{\n"
    r"(?P=i)    probs\[s\] = probs\[s\] / denom;\n"
    r"(?P=i)    s \+= 1;\n"
    r"(?P=i)\}\n")
src, n1 = pat_single.subn("", src)
assert n1 == 4, n1
pat_pair = re.compile(
    r"(?P<i>[ ]*)s = 0;\n"
    r"(?P=i)while s <= pos \{\n"
    r"(?P=i)    probs\[s\] = probs\[s\] / denom;\n"
    r"(?P=i)    probs_b\[s\] = probs_b\[s\] / denom_b;\n"
    r"(?P=i)    s \+= 1;\n"
    r"(?P=i)\}\n")
src, n2 = pat_pair.subn("", src)
assert n2 == 2, n2
assert src.count("splat(probs[s]);") == 6
src = src.replace("splat(probs[s]);", "splat(probs[s] / denom);")
assert src.count("splat(probs_b[s]);") == 2
src = src.replace("splat(probs_b[s]);",
                  "splat(probs_b[s] / denom_b);")
assert "probs[s] = probs[s] / denom;" not in src

# ---- FMA: SIMD dot + weighted-V accumulations, attn
# region only (attn_decode_pair .. argmax_masked_simd).
# Accumulators a0-a3/b0-b3 (dot), o0-o7/w0-w7 (V).
# Scalar dot lines (dot/dot_b += q[..] * kval) do not
# match the accumulator set and stay exact-order.
lines = src.splitlines(keepends=True)
start = next(i for i, l in enumerate(lines)
             if l.startswith("fn attn_decode_pair("))
end = next(i for i, l in enumerate(lines)
           if l.startswith("fn argmax_masked_simd"))
acc = ({"a%d" % i for i in range(4)}
       | {"b%d" % i for i in range(4)}
       | {"o%d" % i for i in range(8)}
       | {"w%d" % i for i in range(8)})
pat = re.compile(r"^(\s*)(\w+) \+= (.+) \* (\w+);\n$")
n_fma = 0
for i in range(start, end):
    m = pat.match(lines[i])
    if m and m.group(2) in acc:
        indent, a, expr, mult = m.groups()
        lines[i] = (f"{indent}{a} = ({expr})"
                    f".mul_add({mult}, {a});\n")
        n_fma += 1
assert n_fma == 192, n_fma  # 96 dot + 96 weighted-V
src = "".join(lines)
assert src.count(".mul_add(") == 192
# scalar exact-order dot untouched in attn region: 12 lines
region = "".join(lines[start:end])
assert len(re.findall(r"^\s*dot(_b)? \+= q", region, re.M)) == 12

open(sys.argv[2], "w").write(src)
print(f"transform ok: denom single {n1} pair {n2} "
      f"fma {n_fma} (96 dot + 96 V)")
