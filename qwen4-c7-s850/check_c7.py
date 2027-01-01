#!/usr/bin/env python3
"""C7 s850 CI gate (synthetic, stdlib): sizing arithmetic vs C6
memory numbers, RSS-cap formula agreement sizing.py <-> engine
estimate constants, jon_run --dry-run export schema, manifest pins
well-formed, --rss-cap-bytes named rejects present in candidate
source. No model, no compiler, no network."""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sizing  # noqa: E402

fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name +
          (f" {detail}" if detail else ""))
    if not cond:
        fails.append(name)


# C6 ideal numbers reproduced exactly (0.266/0.882/3.343 GiB)
for ctx, want in ((8192, 0.266), (32768, 0.882), (131072, 3.343)):
    got = round(sizing.ideal_state(ctx) / sizing.GIB, 3)
    check(f"ideal_state@{ctx}", got == want, f"{got} vs {want}")
# Actual candidate state: 184320 B/tok + fixed
check("actual_state@8192", sizing.actual_state(8192) ==
      184320 * 8192 + 83886080 + 3932160)
check("resident head-incl", sizing.RESIDENT == 2706838016)
t = sizing.table()
rows = {r["ctx_cap_tokens"]: r for r in t["rows"]}
check("bench shelf max ~9.1GiB", rows[256]["max_shelf_gib"] == 9.1)
check("8k shelf max 7.74GiB", rows[8192]["max_shelf_gib"] == 7.74)
check("32k shelf max 3.52GiB", rows[32768]["max_shelf_gib"] == 3.52)
check("128k does not fit", rows[131072]["fits_rss_cap"] is False)
check("shelf8 bench rss 10.9GiB",
      sizing.estimate(8 * sizing.GIB, 256) < 12 * sizing.GIB)
check("shelf8 32k exceeds cap",
      sizing.estimate(8 * sizing.GIB, 32768) > 12 * sizing.GIB)

# Engine source carries the named rejects + same slack constant
rt = open(os.path.join(HERE, "..", "engine-qwen4",
                       "engine_qwen4.rt")).read()
check("rss-cap-exceeded in candidate", "rss-cap-exceeded" in rt)
check("rss-cap-invalid in candidate", "rss-cap-invalid" in rt)
check("slack 268435456 agrees", "268435456" in rt and
      sizing.SLACK == 268435456)
check("no foreign-C linked", "kq4" not in rt.split("fn main")[0]
      .replace("kernels-qwen4/kq4.c NOT", ""))

# Manifest pins
man = json.load(open(os.path.join(HERE, "model-manifest.json")))
check("manifest 3 shards", len(man["shards"]) == 3)
check("manifest total bytes",
      sum(s["size"] for s in man["shards"]) == 32897838496)
check("manifest sha shape", all(
    len(s["sha256"]) == 64 for s in man["shards"]))

# jon_run dry-run: full stepped flow + export schema
with tempfile.TemporaryDirectory() as td:
    out, work = os.path.join(td, "log"), os.path.join(td, "work")
    r = subprocess.run([sys.executable, os.path.join(HERE, "jon_run.py"),
                        "--dry-run", "--out", out, "--work", work],
                       capture_output=True, text=True, timeout=120)
    check("dry-run rc0", r.returncode == 0, r.stderr[-300:])
    s = json.load(open(os.path.join(out, "summary.json")))
    check("schema", s["schema"] == "c7-3450u-log/1")
    check("dry paris exact",
          s["steps"]["paris"]["value"]["paris_exact"] is True)
    b = s["steps"]["bench"]["value"]
    check("dry bench units 4", len(b["units"]) == 4)
    check("dry bench ratio", b["summary"]["4"]["pp_ratio"] == 0.5)
    check("tarball exported", os.path.exists(out + ".tar.gz"))

print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
