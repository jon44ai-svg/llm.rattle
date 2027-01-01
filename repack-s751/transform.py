#!/usr/bin/env python3
"""s751: derive patched vnni_prefill.c from shipped
engine-v20-residue. Loop swap only: row-group outer,
token-block segments inner, so each 16-row weight tile is
loaded once per batch instead of re-streamed per 16-token
block (T=128: 8x). Per-element arithmetic/order unchanged
=> bitwise identical. Pad-rung tail path unchanged.
Anchor-asserted."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..", "engine-v20-residue")

def rep(s, old, new, tag, count=1):
    assert s.count(old) == count, f"{tag}: count={s.count(old)}"
    return s.replace(old, new)

s = open(os.path.join(ENG, "vnni_prefill.c")).read()

# laneB gains a row-group range [g0,g1)
s = rep(s, "int T, int tb, float *out) {",
        "int T, int tb, float *out, int g0, int g1) {", "lane_sig")
s = rep(s, "for (int g = 0; g < m->rows / 16; g++) {",
        "for (int g = g0; g < g1; g++) {", "lane_gloop")

# caller: segments per row-group; pad path keeps full range
old_tail = """  int tb = 0;
  while (T - tb >= 16) { lane16(m, qs, ad, bsums, T, tb, out); tb += 16; }
  int rem = T - tb, rung = pad_rung(rem);"""
new_tail = """  /* s751: row-group outer, token segments inner: weight
   * tile loaded once per batch, reused across segments. */
  int nfull = T / 16, tb = nfull * 16;
  int rem = T - tb, rung = pad_rung(rem);"""
s = rep(s, old_tail, new_tail, "caller_head")

s = rep(s, """    if (rung == 4)
      lane4(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out);
    else
      lane8(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out);""",
"""    if (rung == 4)
      lane4(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out,
            0, m->rows / 16);
    else
      lane8(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out,
            0, m->rows / 16);""", "pad_calls")

# pad path must still run the full 16-blocks before returning
s = rep(s, """    for (int r = 0; r < m->rows; r++)
      memcpy(out + (size_t)r * T + tb, m->pad_out + (size_t)r * rung,
             (size_t)rem * 4);
    return 0;
  }""",
"""    for (int r = 0; r < m->rows; r++)
      memcpy(out + (size_t)r * T + tb, m->pad_out + (size_t)r * rung,
             (size_t)rem * 4);
    int gs = bsums ? 1 : m->rows / 16; /* NULL bsums: lane
     * recomputes them, keep one pass over row-groups */
    for (int g = 0; g < m->rows / 16; g += gs)
      for (int i = 0; i < nfull; i++)
        lane16(m, qs, ad, bsums, T, i * 16, out, g, g + gs);
    return 0;
  }""", "pad_full_blocks")

old_seg = """  if (rem >= 8) { lane8(m, qs, ad, bsums, T, tb, out); tb += 8; rem -= 8; }
  if (rem >= 4) { lane4(m, qs, ad, bsums, T, tb, out); tb += 4; rem -= 4; }
  if (rem >= 2) { lane2(m, qs, ad, bsums, T, tb, out); tb += 2; rem -= 2; }
  if (rem >= 1) lane1(m, qs, ad, bsums, T, tb, out);
  return 0;"""
new_seg = """  int gs = bsums ? 1 : m->rows / 16;
  for (int g = 0; g < m->rows / 16; g += gs) {
    for (int i = 0; i < nfull; i++)
      lane16(m, qs, ad, bsums, T, i * 16, out, g, g + gs);
    int t2 = tb, r2 = rem;
    if (r2 >= 8) { lane8(m, qs, ad, bsums, T, t2, out, g, g + gs); t2 += 8; r2 -= 8; }
    if (r2 >= 4) { lane4(m, qs, ad, bsums, T, t2, out, g, g + gs); t2 += 4; r2 -= 4; }
    if (r2 >= 2) { lane2(m, qs, ad, bsums, T, t2, out, g, g + gs); t2 += 2; r2 -= 2; }
    if (r2 >= 1) lane1(m, qs, ad, bsums, T, t2, out, g, g + gs);
  }
  return 0;"""
s = rep(s, old_seg, new_seg, "segments")

open(os.path.join(HERE, "vnni_prefill.c"), "w").write(s)
print("wrote repack-s751/vnni_prefill.c")
