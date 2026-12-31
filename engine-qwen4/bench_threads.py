#!/usr/bin/env python3
"""C1 (s739) threading gate: bitwise tN==t1 + synthetic scaling.

Standard fixture is too small to parallelize (spawn threshold), so
this builds a larger-geometry synthetic fixture (hidden=384,
ffn=384, vocab=3072, 4 layers LLLF, experts 4/2, no PLE) via the
s115 model + gen_fixture spec/metadata, cached in /tmp. Checks:
stdout bitwise identical for --threads 1/2/4 (big + standard
fixture, incl. tiny-shelf eviction), then median-of-3 wall time
per thread count on the big fixture. Synthetic only, no speed
claim vs ggml; label host CPU + threads in output.
"""
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_qwen4")
sys.path.insert(0, HERE)
import gen_fixture  # noqa: E402
import struct  # noqa: E402

BIG = "/tmp/engine-qwen4-big-s739.gguf"
PROMPT, GEN = "2,10,20,30", "24"


def build_big():
    if os.path.exists(BIG):
        return
    m = gen_fixture.s115.Model(dict(
        hidden=384, hc_low_rank=32, n_head=8, n_head_kv=2,
        head_dim=64, rope_dim=32, rope_sections=(8, 8, 0, 0),
        ssm_nk=4, ssm_nv=8, ssm_d=64, n_expert=4,
        n_expert_used=2, ffn_inter=384, shexp_inter=384,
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
    with open(BIG, "wb") as f:
        f.write(header + b"\x00" * (data_start - len(header))
                + bytes(body))
    print(f"big fixture {BIG} bytes={os.path.getsize(BIG)}")


def run(path, extra, gen=GEN):
    t0 = time.time()
    r = subprocess.run([ENGINE, path, PROMPT, gen, *extra],
                       capture_output=True, text=True)
    wall = time.time() - t0
    assert r.returncode == 0, r.stderr[-500:]
    return r.stdout, r.stderr, wall


def main():
    build_big()
    host = "unknown"
    for ln in open("/proc/cpuinfo"):
        if ln.startswith("model name"):
            host = ln.split(":", 1)[1].strip()
            break
    print(f"host={host} loadavg={os.getloadavg()}")

    # Bitwise: big fixture t1/t2/t4 (+ tiny shelf eviction at t4)
    outs = {}
    for t in (1, 2, 4):
        outs[t], err, _ = run(BIG, ["--threads", str(t)])
        print(f"t{t} shelf: {err.strip().splitlines()[-1]}")
    assert outs[1] == outs[2] == outs[4], "big tN != t1 bitwise"
    tiny, _, _ = run(BIG, ["--threads", "4",
                           "--shelf-bytes", "65536"])
    assert tiny == outs[1], "big t4 tiny-shelf != t1 bitwise"
    print("PASS bitwise big fixture t1==t2==t4, t4 tiny-shelf==t1")

    # Bitwise: standard fixture default/t2/t4
    data, _ = gen_fixture.build()
    std = "/tmp/engine-qwen4-std-s739.gguf"
    with open(std, "wb") as f:
        f.write(data)
    base, _, _ = run(std, [], gen="20")
    for t in (2, 4):
        out, _, _ = run(std, ["--threads", str(t)], gen="20")
        assert out == base, f"standard t{t} != default bitwise"
    print("PASS bitwise standard fixture default==t2==t4")

    # Scaling: median of 3, interleaved t1/t2/t4
    walls = {1: [], 2: [], 4: []}
    for _ in range(3):
        for t in (1, 2, 4):
            _, _, wall = run(BIG, ["--threads", str(t)])
            walls[t].append(wall)
    med = {t: statistics.median(w) for t, w in walls.items()}
    for t in (1, 2, 4):
        print(f"[VM {host} t{t}] median wall {med[t]:.3f}s "
              f"runs={[round(w, 3) for w in walls[t]]} "
              f"speedup_vs_t1={med[1] / med[t]:.2f}x")
    print(f"scaling t4={med[1] / med[4]:.2f}x "
          f"(gate >=2.5x) t2={med[1] / med[2]:.2f}x")
    return 0 if med[1] / med[4] >= 2.5 else 1


if __name__ == "__main__":
    sys.exit(main())
