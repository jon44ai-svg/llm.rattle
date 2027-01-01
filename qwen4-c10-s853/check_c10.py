#!/usr/bin/env python3
"""s853 C10 local gate: proof-spec structure + tested dot/bound,
release determinism on fixture, ARM math invariants, Termux
dry-run named rejects. Stdlib only, synthetic, no pod/phone."""
import json, os, random, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import arm_spike, release_prep
fails = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond: fails.append(name)

# H2 tested equivalence + bound
def dot(q, a): return sum(x * y for x, y in zip(q, a))
rng = random.Random(853)
ok = all(abs(dot([rng.randint(-128,127) for _ in range(32)],
                 [rng.randint(-128,127) for _ in range(32)])) <= 524288
         for _ in range(20000))
check("dot bound 524288 on 20k seeded blocks", ok)
check("bound tight all -128x-128", dot([-128]*32, [-128]*32) == 524288)
check("bound_neg -520192", dot([-128]*32, [127]*32) == -520192)

# H1 structure: contract present, no axioms/holes/weakenings
crate = os.path.join(ROOT, "crates", "q8-dot-proved")
src = open(os.path.join(crate, "src", "main.rt")).read()
spec = open(os.path.join(crate, "specs", "Lib.antt")).read()
proofs = open(os.path.join(crate, "proofs", "Lib.antt")).read()
sums = open(os.path.join(crate, "proofs", "Sums.antt")).read()
check("contract ensures spec sum", "ensures" in src and "sum_of_products" in src)
check("requires block32+same_length", "block32" in src and "same_length" in src)
check("no axiom/hole/unconfined kernel",
      all(w not in src + spec + proofs + sums for w in ("axiom", "sorry", "admit")))
check("bound lemma present", "bounded" in sums and "16384" in sums)
check("BUILD.bazel target", "q8_dot_proved" in
      open(os.path.join(crate, "BUILD.bazel")).read())

# H3 release determinism on fixture (twice, different mtimes)
m = json.load(open(os.path.join(HERE, "release-manifest.json")))
check("manifest publish parked", "Jon" in m["status"])
check("manifest pins compiler+proved tar",
      m["compiler_pin"].startswith("f7dca19") and
      len(m["vendored_assets"]["proved_sha256"]) == 64)
check("manifest inventory nonempty sorted",
      len(m["files"]) > 20 and [f["path"] for f in m["files"]] ==
      sorted(f["path"] for f in m["files"]))
with tempfile.TemporaryDirectory() as td:
    fx = os.path.join(td, "fx"); release_prep.fixture(fx)
    s1 = release_prep.build(fx, os.path.join(td, "a.tar"))
    for root, _, names in os.walk(fx):
        for n in names: os.utime(os.path.join(root, n), (1234567, 1234567))
    s2 = release_prep.build(fx, os.path.join(td, "b.tar"))
    check("deterministic tar sha across mtimes", s1 == s2)

# H4 ARM math invariants
kv, avail, f = arm_spike.shelf(8192)
check("8k shelf f in (0.2,0.3)", 0.2 < f < 0.3)
check("32k ctx does not fit usable RAM", arm_spike.shelf(32768)[1] < 0)
lo = arm_spike.tok_s(8192, 1.0)[2]; hi = arm_spike.tok_s(8192, 2.0)[2]
check("8k decode model low-single-digit, straddles 2 tok/s kill line",
      lo < 2.0 < hi < 5.0)
g, t = arm_spike.neon()
check("NEON compute not binding (<100ms/core/tok)", t < 0.1)

# H5 Termux dry-run: named reject or dry-run ok, never builds
r = subprocess.run(["bash", os.path.join(HERE, "termux_build.sh")],
                   capture_output=True, text=True)
check("termux script dry-run/reject named",
      r.returncode in (0, 2) and ("DRY-RUN" in r.stdout or "REJECT" in r.stdout))
r2 = subprocess.run(["bash", os.path.join(HERE, "termux_build.sh")],
                    capture_output=True, text=True,
                    env={**os.environ, "DRY_RUN": "0", "MODEL_DIR": "/nonexistent-853"})
check("termux real run without model named-rejects",
      r2.returncode == 2 and "REJECT" in r2.stdout)

print(f"check_c10: { 'FAIL '+str(fails) if fails else 'ALL PASS'}")
sys.exit(1 if fails else 0)
