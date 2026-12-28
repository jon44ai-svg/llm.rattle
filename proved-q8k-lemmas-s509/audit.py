#!/usr/bin/env python3
"""s509 q8k quantize lemma map checks [VM, stdlib only]."""
import math, os, random, re, struct, subprocess, sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
def read(p):
    with open(os.path.join(ROOT, p)) as f: return f.read()

# H1: definition identity q8k specs vs q4k specs
def defs(text, names):
    out = {}
    lines = text.splitlines()
    for i, l in enumerate(lines):
        m = re.match(r"abbrev pub (\w+) :", l)
        if m and m.group(1) in names:
            block = [l]
            j = i + 1
            while j < len(lines) and lines[j].strip() and not lines[j].startswith("--"):
                block.append(lines[j]); j += 1
            out[m.group(1)] = "\n".join(block)
    return out

names = ["at_q", "Within", "AllQ8", "qsum_from", "BsumsOf"]
q8 = defs(read("crates/q8k-quantize/specs/Lib.antt"), names)
q4 = defs(read("crates/q4k-block/specs/Lib.antt"), names)
print("H1 defs found q8k:", sorted(q8), "q4k:", sorted(q4))
for n in names:
    print(f"H1 {n}: identical={q8.get(n) == q4.get(n)}")

# H2: integer lemmas pub in q4k proofs, hole-free
proofs = read("crates/q4k-block/proofs/Lib.antt")
for lem in ["all-q8-replicate", "all-q8-set", "qsum-from-bound",
            "qsum-from-split", "bsums-bound", "within-add"]:
    print(f"H2 pub {lem}:", bool(re.search(rf"^pub {re.escape(lem)} :", proofs, re.M)))
holes = re.findall(r"\b(axiom|admit|sorry|hole)\b", proofs)
print("H2 holes in q4k proofs/Lib.antt:", holes)

# H3: missing set / crate shape / CI exclusion
print("H3 q8k proofs/ exists:", os.path.isdir(os.path.join(ROOT, "crates/q8k-quantize/proofs")))
print("H3 q8k BUILD.bazel exists:", os.path.exists(os.path.join(ROOT, "crates/q8k-quantize/BUILD.bazel")))
ci = read(".github/workflows/ci.yml")
proved = ci.split("proved:")[-1]
print("H3 q8k in proved job:", "q8k" in proved, "| in unproved/python:", "q8k_quantize" in ci)
gate = read("tools/check_proved_ci.py")
print("H3 gate asserts q8k excluded:", "q8k-quantize" in gate and "not in" in gate)
src = read("crates/q8k-quantize/src/main.rt")
code = "\n".join(l for l in src.splitlines() if not l.strip().startswith("//"))
print("H3 src requires/ensures contract (code, comments stripped):",
      bool(re.search(r"\b(requires|ensures)\b", code)),
      "| unconfined count:", src.count("#[unconfined]"))
for pat in ["nearest_int", "HypothesisH", "round-half-even"]:
    hits = []
    for crate in ["q4k-block", "q6k-block", "matvec-proved", "matvec-q6-proved", "q4k-asm"]:
        d = os.path.join(ROOT, "crates", crate, "proofs")
        for fn in os.listdir(d):
            if pat in open(os.path.join(d, fn)).read(): hits.append(f"{crate}/{fn}")
    print(f"H3 proved-proofs mention {pat!r}:", hits)

# H4: numeric mirrors (f32 via struct)
def f32(x): return struct.unpack("f", struct.pack("f", x))[0]
def nearest_int(p):
    val = f32(p + 12582912.0)
    bits = struct.unpack("I", struct.pack("f", val))[0]
    return (bits & 0x007FFFFF) - 0x00400000
def rhe(p):  # round half even, exact for grid values
    fl = math.floor(p); frac = p - fl
    if frac < 0.5: return fl
    if frac > 0.5: return fl + 1
    return fl if fl % 2 == 0 else fl + 1

bad = 0; n = 0
for k in range(-128 * 1024, 128 * 1024 + 1):
    p = f32(k / 1024.0); n += 1
    if nearest_int(p) != rhe(p): bad += 1
print(f"H4 nearest_int==rhe grid [-128,128] step 2^-10: n={n} mismatches={bad}")
print("H4 ties:", nearest_int(127.5), nearest_int(-127.5),
      nearest_int(0.5), nearest_int(1.5), nearest_int(-0.5), nearest_int(-1.5))

def quantize(x):
    maxv = amax = 0.0
    for v in x:
        if abs(v) > amax: amax, maxv = abs(v), v
    if amax == 0.0: return 0.0, [0]*256, [0]*16
    iscale = f32(-127.0 / maxv)
    qs = []
    for v in x:
        q = nearest_int(f32(iscale * v))
        qs.append(127 if q > 127 else q)  # engine: upper clamp only, no lower
    bs = [sum(qs[b*16:(b+1)*16]) for b in range(16)]
    return f32(1.0 / iscale), qs, bs

rng = random.Random(509)
viol = 0; maxbsum = 0; trials = 0
cases = []
for scale in [2.0**-121, 2.0**-100, 1e-30, 1.0, 1e30, 3.4028235e38]:
    for _ in range(200):
        # pin amax = scale exactly so HypothesisH (amax>=2^-121) holds
        x = [f32(rng.uniform(-1, 1) * scale) for _ in range(256)]
        x[0] = f32(scale) if rng.random() < 0.5 else f32(-scale)
        cases.append(x)
cases.append([0.0]*256)
cases.append([f32(-1.0)]*16 + [f32(1.0)]*240)
for x in cases:
    trials += 1
    d, qs, bs = quantize(x)
    if not all(-127 <= q <= 127 for q in qs): viol += 1
    if bs != [sum(qs[b*16:(b+1)*16]) for b in range(16)]: viol += 1
    maxbsum = max(maxbsum, max(abs(b) for b in bs))
print(f"H4 quantize under H: trials={trials} AllQ8/BsumsOf violations={viol} max|bsum|={maxbsum}")

# H is load-bearing: amax below 2^-121, finite nonzero
found = None
for e in range(-122, -160, -1):
    x = [f32(2.0**e)] + [0.0]*255
    if x[0] == 0.0: continue
    iscale = f32(-127.0 / x[0])
    d, qs, bs = quantize(x)
    if not math.isfinite(iscale) or not all(-127 <= q <= 127 for q in qs):
        found = (e, x[0], iscale, qs[0]); break
print("H4 below-H counterexample (exp, amax, iscale, q0):", found)

# H5: harness + gate
for cmd in [["python3", "-I", "crates/q8k-quantize/harness.py"],
            ["python3", "tools/check_proved_ci.py"]]:
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print("H5", " ".join(cmd), "rc=", r.returncode, (r.stdout + r.stderr).strip().splitlines()[-1:])
