#!/usr/bin/env python3
"""s862 paired PLD on/off [VM t1 taskset -c 3]: raw continuation
prompts (code/jsonl/prose, ~first 1200 chars), gen128 greedy,
AB/BA rounds, gen ids asserted equal per pair. flock-serialized."""
import fcntl, os, re, statistics, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.environ.get("BIN", "/tmp/pld-s862/engine_pld")
MODEL = os.path.expanduser("~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf")
ROUNDS = int(os.environ.get("ROUNDS", "4"))
PROMPTS = {
    "code": open(f"{ROOT}/lookup-s774/spike.py").read()[:1200],
    "jsonl": open(f"{ROOT}/.kanban/items.jsonl").read()[:1200],
    "prose": open(f"{ROOT}/bench-perplexity/corpus/alice.txt").read()[:1200],
}

def run(corpus, pld):
    r = subprocess.run(["taskset", "-c", "3", BIN, MODEL, "--raw",
                        "--prompt", PROMPTS[corpus], "--gen", "128",
                        "--vnni", "auto", "--pld", pld],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (corpus, pld, r.stdout[-400:], r.stderr[-400:])
    ids = [ln.split()[2] for ln in r.stdout.splitlines() if ln.startswith("gen ")]
    dec = float(re.search(r"decode_tok_s=([\d.]+)", r.stdout).group(1))
    plen = int(re.search(r"prompt_len=(\d+)", r.stdout).group(1))
    stats = [ln for ln in r.stdout.splitlines() if ln.startswith("pld rounds")]
    print(f"  {corpus} pld={pld} plen={plen} dec={dec:.2f} n={len(ids)} "
          f"{stats[0] if stats else ''}", flush=True)
    return dec, ids, stats[0] if stats else ""

def main():
    lock = open("/tmp/llm-rattle-quiet-bench.lock", "w")
    print("waiting for bench lock...", flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    print("loadavg", open("/proc/loadavg").read().strip(), flush=True)
    for corpus in os.environ.get("CORPORA", ",".join(PROMPTS)).split(","):
        ratios, last_stats = [], ""
        for i in range(ROUNDS):
            order = ["off", "on"] if i % 2 == 0 else ["on", "off"]
            res = {a: run(corpus, a) for a in order}
            assert res["off"][1] == res["on"][1], (corpus, "IDS DIFFER")
            ratio = res["on"][0] / res["off"][0]
            ratios.append(ratio)
            last_stats = res["on"][2]
            print(f"{corpus} round{i} ratio {ratio:.4f} ids_equal=1 "
                  f"loadavg {open('/proc/loadavg').read().split()[0]}", flush=True)
        print(f"RESULT {corpus} paired_median {statistics.median(ratios):.4f} "
              f"range {min(ratios):.4f}-{max(ratios):.4f} "
              f"ratios {[round(x,4) for x in ratios]} {last_stats}", flush=True)
    print("loadavg after", open("/proc/loadavg").read().strip())

if __name__ == "__main__":
    sys.exit(main())
