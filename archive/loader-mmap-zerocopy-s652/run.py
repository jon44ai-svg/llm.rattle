#!/usr/bin/env python3
"""s652: 5 rounds x 5 arms, order rotated, taskset -c 3 [VM t1].
Hypotheses in README.md (committed before any build/run)."""
import json, os, statistics, subprocess

MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ARMS = ["zerocopy_lazy", "zerocopy_touch", "zerocopy_populate",
        "arena_pread", "arena_zero"]
HERE = os.path.dirname(os.path.abspath(__file__))

def loadavg():
    return open("/proc/loadavg").read().split()[0]

rows = []
for rnd in range(5):
    order = ARMS[rnd:] + ARMS[:rnd]
    for arm in order:
        la = loadavg()
        out = subprocess.run(
            ["taskset", "-c", "3", os.path.join(HERE, "micro"), arm, MODEL],
            capture_output=True, text=True, check=True).stdout.strip()
        r = {"round": rnd, "loadavg_before": float(la)}
        for kv in out.split():
            k, v = kv.split("=", 1)
            try: r[k] = float(v)
            except ValueError: r[k] = v
        rows.append(r)
        print(rnd, out, "loadavg", la, flush=True)

json.dump(rows, open(os.path.join(HERE, "results.json"), "w"), indent=1)
by = {a: [r for r in rows if r["arm"] == a] for a in ARMS}
def paired(a, b, key):
    rs = [by[a][i][key] / by[b][i][key] for i in range(5)
          if by[b][i][key] > 0]
    return round(statistics.median(rs), 4), [round(x, 3) for x in rs]
def med(a, key):
    return round(statistics.median([r[key] for r in by[a]]), 4)
print("\n== summary [VM t1] medians ==")
for a in ARMS:
    print(a, {k: med(a, k) for k in
          ["t_ready", "t_load", "t_stream2", "t_drop", "rss_kb",
           "hwm_kb", "pss_kb", "private_kb", "shared_kb", "minflt",
           "rss_after_kb"]},
          "sums", sorted({r["sum"] for r in by[a]}),
          "table_hash", sorted({r["table_hash"] for r in by[a]}),
          "misaligned32", sorted({r["misaligned32"] for r in by[a]}),
          "tensors/q4k/q6k/f32", [(r["tensors"], r["q4k"], r["q6k"],
                                   r["f32t"]) for r in by[a][:1]],
          "data_start", sorted({r["data_start"] for r in by[a]}))
for a, b, k in [("zerocopy_touch", "arena_pread", "t_stream2"),
                ("zerocopy_populate", "zerocopy_touch", "t_load"),
                ("zerocopy_touch", "arena_zero", "t_load"),
                ("arena_pread", "arena_zero", "t_load"),
                ("zerocopy_lazy", "arena_pread", "t_ready")]:
    print(f"paired {a}/{b} {k}: median+rounds", paired(a, b, k))
