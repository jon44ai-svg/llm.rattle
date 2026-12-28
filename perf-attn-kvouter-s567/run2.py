#!/usr/bin/env python3
"""s567 retry [VM t1]: same A/B/A2 pp512 paired bench as run.py,
memory-gated per run (MemAvailable >= 2000 MiB) after run1 OOM
rc=-9 kills. Verify not repeated (same binaries, run1 verify
passed). Hypotheses v2 in README.md, committed before retry."""
import json, os, statistics, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run import BINS, HERE, MODEL, ORDER, ROUNDS, bench_cmd, loadavg, \
    run_one, sha256

MEM_MIN_KB, POLL_S, MAX_WAIT_S = 2000 * 1024, 15, 1200


def mem_available_kb():
    for ln in open("/proc/meminfo"):
        if ln.startswith("MemAvailable:"):
            return int(ln.split()[1])
    return None


def mem_gate(tag):
    t0, trace = time.time(), []
    while True:
        avail = mem_available_kb()
        trace.append({"t_s": round(time.time() - t0, 1),
                      "mem_avail_kb": avail, "load": loadavg()})
        print(f"mem-gate {tag} t={trace[-1]['t_s']}s "
              f"avail_mb={avail // 1024} load={trace[-1]['load']}",
              flush=True)
        if avail >= MEM_MIN_KB:
            return {"waited_s": trace[-1]["t_s"], "trace": trace}
        if time.time() - t0 >= MAX_WAIT_S:
            raise SystemExit(f"MEM GATE TIMEOUT {tag}")
        time.sleep(POLL_S)


def main():
    meta = {"start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                       time.gmtime()),
            "rounds": ROUNDS, "model": MODEL,
            "model_sha256": sha256(MODEL), "bins": BINS,
            "bin_sha256": {k: sha256(v) for k, v in BINS.items()},
            "mem_min_kb": MEM_MIN_KB, "loadavg_start": loadavg(),
            "mem_avail_start_kb": mem_available_kb()}
    print(json.dumps(meta), flush=True)
    results = []
    for rnd in range(1, ROUNDS + 1):
        for pos, name in enumerate(ORDER[rnd - 1], 1):
            gate = mem_gate(f"r{rnd}p{pos}_{name}")
            r = run_one(f"r{rnd}p{pos}_{name}", bench_cmd(name))
            r.update({"round": rnd, "pos": pos, "name": name,
                      "mem_gate_waited_s": gate["waited_s"],
                      "mem_gate_trace": gate["trace"]})
            results.append(r)
            if r["rc"] != 0 or r["pp"] is None:
                with open(os.path.join(HERE, "results2.json"),
                          "w") as f:
                    json.dump({"meta": meta, "results": results},
                              f, indent=1)
                raise SystemExit(f"RUN FAILED {r['tag']} rc={r['rc']}")
    lines, summ = [], {"medians": {}, "ratios": {}}
    for name in ("A", "B", "A2"):
        rs = sorted([r for r in results if r["name"] == name],
                    key=lambda r: r["round"])
        for metric in ("pp", "tg"):
            vals = [r[metric] for r in rs]
            med = statistics.median(vals)
            summ["medians"][f"{name}_{metric}"] = {
                "vals_by_round": vals, "median": med,
                "min": min(vals), "max": max(vals),
                "spread_pct": round(100 * (max(vals) - min(vals))
                                    / med, 1)}
            lines.append(f"[VM t1] {name} {metric}: "
                         f"vals_by_round={vals} median={med:.2f} "
                         f"range={min(vals):.2f}-{max(vals):.2f} "
                         f"spread={summ['medians'][f'{name}_{metric}']['spread_pct']}%")
    for num, den in (("B", "A"), ("B", "A2"), ("A2", "A")):
        for metric in ("pp", "tg"):
            paired = []
            for rnd in range(1, ROUNDS + 1):
                x = next(r[metric] for r in results
                         if r["name"] == num and r["round"] == rnd)
                a = next(r[metric] for r in results
                         if r["name"] == den and r["round"] == rnd)
                paired.append(round(x / a, 4))
            pm = statistics.median(paired)
            summ["ratios"][f"{num}/{den}_{metric}"] = {
                "paired_by_round": paired,
                "paired_median": round(pm, 4),
                "paired_spread_pct": round(
                    100 * (max(paired) - min(paired)) / pm, 1)}
            e = summ["ratios"][f"{num}/{den}_{metric}"]
            lines.append(f"[VM t1] ratio {num}/{den} {metric}: "
                         f"paired_by_round={paired} "
                         f"paired_median={e['paired_median']:.4f} "
                         f"paired_spread={e['paired_spread_pct']}%")
    for k in ("steal_cpu3_pct", "steal_allcpu_pct",
              "mem_gate_waited_s"):
        summ[k] = [r[k] for r in results]
        lines.append(f"[VM t1] {k}: {summ[k]}")
    loads = [r["load_before"][0] for r in results]
    summ["load_before_1m"] = loads
    lines.append(f"[VM t1] load_before_1m: {loads}")
    shas = sorted({r["gen_sha"] for r in results})
    summ["gen_sha_set"] = shas
    summ["fallback_set"] = sorted({r["fallback"] for r in results})
    summ["prefill_tokens_set"] = sorted(
        {r["prefill_tokens"] for r in results})
    summ["rc_set"] = sorted({r["rc"] for r in results})
    lines.append(f"[VM t1] gen_sha set: {shas} "
                 f"fallback={summ['fallback_set']} "
                 f"prefill_tokens={summ['prefill_tokens_set']} "
                 f"rc={summ['rc_set']}")
    meta["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta["loadavg_end"] = loadavg()
    with open(os.path.join(HERE, "results2.json"), "w") as f:
        json.dump({"meta": meta, "results": results,
                   "summary": summ}, f, indent=1)
    with open(os.path.join(HERE, "summary2.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
