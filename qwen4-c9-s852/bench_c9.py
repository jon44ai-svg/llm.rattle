"""C9 synthetic throughput shape + acceptance measurement.

Wall numbers are [VM t1, contended, direction-only] Python-loop
timings; the byte model is the transferable shape. Acceptance of
real drafts on the synthetic trunk is reported as measured (the
trunk has no copy ability, so n-gram acceptance is a floor
artifact); controlled-alpha rows size the pod-leg decision.
"""
import os, platform, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serving as sv


def host():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def bench_gen(batch, grouped, prompts, n=24, reps=3):
    best = None
    for _ in range(reps):
        states = [sv.State() for _ in range(batch)]
        for pos in range(len(prompts[0])):
            lg = sv.forward(states,
                            [prompts[i][pos] for i in range(batch)],
                            grouped=grouped)
        t0 = time.perf_counter()
        for _ in range(n):
            toks = [sv.argmax(x) for x in lg]
            lg = sv.forward(states, toks, grouped=grouped)
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return batch * n / best


def main():
    print("host %s t1 (contended, direction-only)" % host())
    rng = random.Random(852)
    prompts = [[rng.randrange(1, sv.VOCAB) for _ in range(12)]
               for _ in range(8)]
    print("\nbatching gen shape (synthetic trunk, grouped vs serial):")
    base = None
    for batch in (1, 2, 4, 8):
        serial = bench_gen(batch, False, prompts)
        grouped = bench_gen(batch, True, prompts)
        if base is None:
            base = grouped
        bm = sv.batch_byte_model(batch)
        print("  b=%d serial %7.1f tok/s grouped %7.1f tok/s "
              "agg/single=%.2f byte_amort=%.3f unique_exp=%.2f"
              % (batch, serial, grouped, grouped / base,
                 bm["amortization"], bm["unique_experts"]))
    print("\nbyte model at real widths (256 experts, top-8; "
          "dense = D expert-units/step):")
    for dense in (0, 4, 8, 16):
        row = []
        for batch in (1, 2, 4, 8, 16):
            bm = sv.batch_byte_model(batch, topk=8, n_expert=256,
                                     exp_bytes=1, dense_bytes=dense)
            row.append("b%d=%.3f" % (batch, bm["amortization"]))
        print("  dense=%2d  %s" % (dense, " ".join(row)))
    print("\nspeculative acceptance (synthetic trunk, greedy gen):")
    prompt = prompts[0] * 2
    for kind in ("ngram", "small"):
        for gamma in (2, 4, 8):
            _, st = sv.speculative(prompt, 96, kind, gamma)
            print("  %-6s gamma=%d raw_acc=%.3f tok/step=%.3f "
                  "net@draft%s=%.3f"
                  % (kind, gamma, st["acceptance"],
                     st["tokens_per_step"],
                     "0.001" if kind == "ngram" else "0.15",
                     sv.spec_speedup_model(
                         st["tokens_per_step"], gamma,
                         0.001 if kind == "ngram" else 0.15)))
    print("\ncontrolled-alpha acceptance sweep (gamma=4; alpha = "
          "conditional per-token agreement):")
    for alpha in (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        _, st = sv.speculative(prompt, 384,
                               "controlled:%s:11" % alpha, 4)
        print("  alpha=%.1f raw_acc=%.3f tok/step=%.3f (iid %.3f) "
              "net@draft0.05=%.3f net@draft0.15=%.3f"
              % (alpha, st["acceptance"], st["tokens_per_step"],
                 sv.expected_tokens_per_step(alpha, 4),
                 sv.spec_speedup_model(st["tokens_per_step"], 4, 0.05),
                 sv.spec_speedup_model(st["tokens_per_step"], 4, 0.15)))
    print("\nprefix cache: snapshot bytes=%d (synth state), "
          "real KV f32 184320 B/tok (C7) + delta-net S fixed"
          % len(sv.State().snapshot()))


if __name__ == "__main__":
    main()
