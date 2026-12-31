#!/usr/bin/env python3
"""C2 (s740) SIMD gate: kernel bench + synthetic numerics.

1. `--bench-matvec` real-shape kernels [t1]: Q4_K 512x2048 and
   Q8_0 8192x2048 SIMD gain >= 2.0x vs scalar (median of 5
   interleaved rounds, quantization included in SIMD time).
2. Big fixture (hidden=384, vocab=3072, bench_threads geometry;
   head/dense SIMD-active, Q4_K cols=384 scalar fallback -- named
   gap, expert SIMD numerics gated by kernel bench + final pod):
   simd-on vs --exact greedy ids + step argmax identical,
   max|dlogit| <= 0.05, per-position max|dlogit| printed,
   KL(simd||exact) mean <= 1e-3 per position (proxy; real KL vs
   ggml is final-pod only).
3. Bitwise: simd-on t1==t2==t4, --exact t4==t1 (big fixture);
   standard fixture default == --exact (all matvecs <64K elems).
Synthetic only, no speed claim vs ggml; host CPU labelled.
"""
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_qwen4")
sys.path.insert(0, HERE)
import bench_threads  # noqa: E402  (build_big, BIG, PROMPT, GEN)
import gen_fixture  # noqa: E402


def run(path, extra, gen=bench_threads.GEN):
    r = subprocess.run([ENGINE, path, bench_threads.PROMPT, gen,
                        *extra], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    return r.stdout


def parse(out):
    steps, vals, gens = {}, {}, []
    for ln in out.splitlines():
        p = ln.split()
        if p[0] == "step":
            steps[int(p[1])] = (int(p[2]), int(p[3]))
        elif p[0] == "vals":
            vals.setdefault(int(p[2]), {})[int(p[3])] = float(p[4])
        elif p[0] == "gen":
            gens.append(int(p[2]))
    return steps, vals, gens


def main():
    bench_threads.build_big()
    host = "unknown"
    for ln in open("/proc/cpuinfo"):
        if ln.startswith("model name"):
            host = ln.split(":", 1)[1].strip()
            break
    print(f"host={host} loadavg={os.getloadavg()}")

    # 1. Kernel bench
    r = subprocess.run([ENGINE, "--bench-matvec"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    gains = {}
    for ln in r.stdout.splitlines():
        print(f"[VM {host} t1] {ln}")
        p = ln.split()
        gains[p[1]] = float(p[5].split("=")[1].rstrip("x"))
    assert gains["q4_k"] >= 2.0, gains
    assert gains["q8_0"] >= 2.0, gains
    print("PASS kernel gain q4_k/q8_0 >= 2.0x")

    # 2. Big fixture simd vs exact numerics
    out_simd = run(bench_threads.BIG, [])
    out_exact = run(bench_threads.BIG, ["--exact"])
    s_steps, s_vals, s_gen = parse(out_simd)
    e_steps, e_vals, e_gen = parse(out_exact)
    assert s_gen == e_gen, (s_gen, e_gen)
    assert s_steps == e_steps, "step tok/argmax differ"
    max_d, kls = 0.0, []
    for pos in sorted(e_vals):
        assert set(s_vals[pos]) == set(e_vals[pos])
        d = max(abs(s_vals[pos][i] - e_vals[pos][i])
                for i in e_vals[pos])
        max_d = max(max_d, d)
        # KL(simd || exact) over emitted logits (full vocab here)
        ms = max(s_vals[pos].values())
        me = max(e_vals[pos].values())
        zs = sum(math.exp(v - ms) for v in s_vals[pos].values())
        ze = sum(math.exp(v - me) for v in e_vals[pos].values())
        kl = 0.0
        for i in e_vals[pos]:
            ps = math.exp(s_vals[pos][i] - ms) / zs
            if ps > 0:
                kl += ps * ((s_vals[pos][i] - ms - math.log(zs))
                            - (e_vals[pos][i] - me - math.log(ze)))
        kls.append(kl)
        print(f"pos {pos} max|dlogit|={d:.6f} KL={kl:.3e}")
    mean_kl = sum(kls) / len(kls)
    print(f"max|dlogit|={max_d:.6f} (bound 0.05) "
          f"KL mean={mean_kl:.3e} max={max(kls):.3e} (bound 1e-3)")
    assert max_d <= 0.05
    assert mean_kl <= 1e-3
    print("PASS big-fixture ids/argmax identical, logit/KL bounds")

    # 3. Bitwise threading + standard fixture default==exact
    for t in (2, 4):
        assert run(bench_threads.BIG, ["--threads", str(t)]) \
            == out_simd, f"simd t{t} != t1"
    assert run(bench_threads.BIG,
               ["--exact", "--threads", "4"]) == out_exact
    print("PASS bitwise simd t1==t2==t4, exact t4==t1 (big)")
    data, _ = gen_fixture.build()
    std = "/tmp/engine-qwen4-std-s740.gguf"
    with open(std, "wb") as f:
        f.write(data)
    assert run(std, [], gen="20") == run(std, ["--exact"], gen="20")
    assert run(std, ["--simd", "off"], gen="20") \
        == run(std, ["--exact"], gen="20")
    print("PASS standard fixture default==--exact==--simd off")
    return 0


if __name__ == "__main__":
    sys.exit(main())
