#!/usr/bin/env python3
"""s880 paired PLD (shipped residue) off/k1/k2/k3/adapt [VM t1 taskset -c 3]: raw continuation
code/jsonl (s862 prompts), gen128 greedy, rotating order, ROUNDS=6,
ids asserted equal all arms every round. flock-serialized."""
import fcntl, os, re, statistics, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("BIN", "/tmp/residue-combined/engine_residue")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ROUNDS = int(os.environ.get("ROUNDS", "6"))
ARMS = {"off": ["--pld", "off"],
        "k1": ["--pld", "on", "--pld-k", "1"],
        "k2": ["--pld", "on", "--pld-k", "2"],
        "k3": ["--pld", "on", "--pld-k", "3"],
        "adapt": ["--pld", "on", "--pld-k", "adapt"]}
PROMPTS = {
    "code": open(f"{ROOT}/lookup-s774/spike.py").read()[:1200],
    "jsonl": open(f"{ROOT}/.kanban/items.jsonl").read()[:1200],
}
def run(corpus, arm):
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--raw",
                        "--prompt", PROMPTS[corpus], "--gen", "128",
                        "--vnni", "auto"] + ARMS[arm],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (corpus, arm, r.stdout[-400:], r.stderr[-400:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    dec = float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1))
    plen = int(re.search(r"prompt_len=(\d+)", r.stdout).group(1))
    stats = [ln for ln in r.stdout.splitlines() if ln.startswith("pld k=")]
    print(f"  {corpus} {arm} plen={plen} dec={dec:.2f} n={len(ids)} "
          f"{stats[0] if stats else ''}", flush=True)
    return dec, ids, stats[0] if stats else ""
def main():
    lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
    print("waiting for bench lock...", flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
    names = list(ARMS)
    for corpus in os.environ.get("CORPORA", ",".join(PROMPTS)).split(","):
        ratios = {a: [] for a in ("k1", "k2", "k3", "adapt")}
        k23, abf, last = [], [], {}
        for i in range(ROUNDS):
            order = names[i % 5:] + names[:i % 5]
            res = {a: run(corpus, a) for a in order}
            assert len({tuple(res[a][1]) for a in names}) == 1, (corpus, "IDS DIFFER")
            for a in ratios:
                ratios[a].append(res[a][0] / res["off"][0])
            k23.append(res["adapt"][0] / res["k3"][0])
            abf.append(res["adapt"][0] / max(res[a][0] for a in ("k1", "k2", "k3")))
            last = {a: res[a][2] for a in ("k1", "k2", "k3", "adapt")}
            print(f"{corpus} round{i} k1/off {ratios['k1'][-1]:.4f} "
                  f"k2/off {ratios['k2'][-1]:.4f} k3/off {ratios['k3'][-1]:.4f} "
                  f"adapt/off {ratios['adapt'][-1]:.4f} adapt/k3 {k23[-1]:.4f} "
                  f"adapt/bestfixed {abf[-1]:.4f} "
                  f"ids_equal=1 loadavg {open('/proc/loadavg').read().split()[0]}",
                  flush=True)
        for a in ("k1", "k2", "k3", "adapt"):
            print(f"RESULT {corpus} {a}/off paired_median "
                  f"{statistics.median(ratios[a]):.4f} range "
                  f"{min(ratios[a]):.4f}-{max(ratios[a]):.4f} ratios "
                  f"{[round(x,4) for x in ratios[a]]} {last[a]}", flush=True)
        print(f"RESULT {corpus} adapt/k3 paired_median "
              f"{statistics.median(k23):.4f} range {min(k23):.4f}-{max(k23):.4f}",
              flush=True)
        print(f"RESULT {corpus} adapt/bestfixed paired_median "
              f"{statistics.median(abf):.4f} range {min(abf):.4f}-{max(abf):.4f} "
              f"ratios {[round(x,4) for x in abf]}", flush=True)
    print("loadavg after", open("/proc/loadavg").read().strip())
if __name__ == "__main__":
    sys.exit(main())
