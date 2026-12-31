#!/usr/bin/env python3
"""C3 (s741) gate: persistent pool + grouped-expert prefill matmat.

Builds a hidden=512 synthetic fixture (cols % 256 == 0, so Q4_K
expert SIMD + grouped matmat actually dispatch -- the C1/C2 big
fixture at cols=384 falls back scalar for experts). Checks:
--prefill == decode bitwise (simd t1/t4, --exact), pool tN==t1
bitwise; then median-of-5 interleaved wall C3 vs C2 binary
(/tmp/engine_qwen4_c2 if present) for decode gen t1/t2/t4 and
37-token prefill t1/t4. Synthetic only, no ggml claim; host CPU
+ threads labelled. VM quota ~1.5 CPU caps thread scaling."""
import os
import statistics
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_qwen4")
C2 = "/tmp/engine_qwen4_c2"
sys.path.insert(0, HERE)
import bench_threads  # noqa: E402
import gen_fixture  # noqa: E402

FIX = "/tmp/engine-qwen4-c3-512.gguf"
PROMPT37 = ",".join(str((i * 37 + 11) % 3000) for i in range(37))


def build_fixture():
    if os.path.exists(FIX):
        return
    m = gen_fixture.s115.Model(dict(
        hidden=512, hc_low_rank=32, n_head=8, n_head_kv=2,
        head_dim=64, rope_dim=32, rope_sections=(8, 8, 0, 0),
        ssm_nk=4, ssm_nv=8, ssm_d=64, n_expert=4,
        n_expert_used=2, ffn_inter=512, shexp_inter=512,
        indexer_dim=64, vocab=3072, ple_layer=None))
    c = m.c
    meta = gen_fixture.metadata(c, m, ple=False, qsa=True)
    spec = gen_fixture.tensor_specs(c, m, ple=False)
    infos, blobs, offset = b"", [], 0
    for name, dims, tid, w in spec:
        data = gen_fixture.QUANT[tid](w)
        blobs.append((offset, data))
        infos += (gen_fixture.s(name)
                  + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset = (offset + len(data) + 31) // 32 * 32
    header = (b"GGUF" + struct.pack("<IQQ", 3, len(spec), len(meta))
              + b"".join(gen_fixture.s(k) + v for k, v in meta)
              + infos)
    data_start = (len(header) + 31) // 32 * 32
    body = bytearray(offset)
    for off, data in blobs:
        body[off:off + len(data)] = data
    with open(FIX, "wb") as f:
        f.write(header + b"\x00" * (data_start - len(header))
                + bytes(body))
    print(f"c3 fixture {FIX} bytes={os.path.getsize(FIX)}")


def run(engine, prompt, gen, extra=()):
    r = subprocess.run([engine, FIX, prompt, str(gen), *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    return r.stdout


def timed(engine, prompt, gen, extra=()):
    t0 = time.perf_counter()
    run(engine, prompt, gen, extra)
    return time.perf_counter() - t0


def interleaved(label, prompt, gen, extra):
    """Median wall C3 vs C2, alternating order per round."""
    c3, c2 = [], []
    for rnd in range(5):
        order = [(ENGINE, c3), (C2, c2)] if rnd % 2 == 0 \
            else [(C2, c2), (ENGINE, c3)]
        for eng, acc in order:
            acc.append(timed(eng, prompt, gen, extra))
    m3, m2 = statistics.median(c3), statistics.median(c2)
    print(f"{label}: C3 median={m3:.3f}s C2 median={m2:.3f}s "
          f"ratio C2/C3={m2 / m3:.3f}x "
          f"(C3 rounds {[round(x, 3) for x in c3]}, "
          f"C2 {[round(x, 3) for x in c2]})")
    return m2 / m3


def main():
    build_fixture()
    host = "unknown"
    with open("/proc/cpuinfo") as f:
        for ln in f:
            if ln.startswith("model name"):
                host = ln.split(":", 1)[1].strip()
                break
    print(f"host={host} loadavg={os.getloadavg()}")

    # Bitwise: grouped prefill == decode, pool tN == t1.
    dec = run(ENGINE, PROMPT37, 8)
    assert run(ENGINE, PROMPT37, 8, ["--prefill"]) == dec, \
        "prefill simd t1 != decode"
    assert run(ENGINE, PROMPT37, 8,
               ["--prefill", "--threads", "4"]) == dec, \
        "prefill simd t4 != decode t1"
    assert run(ENGINE, PROMPT37, 8, ["--threads", "2"]) == dec
    assert run(ENGINE, PROMPT37, 8, ["--threads", "4"]) == dec
    dec_exact = run(ENGINE, PROMPT37, 8, ["--exact"])
    assert run(ENGINE, PROMPT37, 8,
               ["--exact", "--prefill", "--threads", "4"]) \
        == dec_exact, "prefill exact t4 != decode exact"
    print("PASS grouped prefill == decode bitwise "
          "(simd t1/t4, exact t4; 37-token, hidden=512)")
    print("PASS pool bitwise t1==t2==t4 (decode, hidden=512)")

    if not os.path.exists(C2):
        print(f"SKIP C2 comparison: {C2} absent")
        return 0
    # C3 output must also equal C2 output bitwise (same numerics).
    assert run(C2, PROMPT37, 8) == dec, "C3 decode != C2 decode"
    assert run(C2, PROMPT37, 8, ["--prefill"]) == dec
    print("PASS C3 stdout == C2 stdout bitwise (decode+prefill)")

    for t in (1, 2, 4):
        interleaved(f"[VM {host} t{t}] decode prompt4 gen24",
                    "2,10,20,30", 24, ["--threads", str(t)])
    for t in (1, 4):
        interleaved(f"[VM {host} t{t}] prefill prompt37 gen2",
                    PROMPT37, 2,
                    ["--prefill", "--threads", str(t)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
