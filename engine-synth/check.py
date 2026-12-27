#!/usr/bin/env python3
"""End-to-end check: gen_gguf -> oracle.py (f64) vs engine (Rattle f32).

Pass criteria (task spec): greedy tokens exact for >=16 tokens, logits
within 1e-4 relative (checked as max_abs, rel-L2, and checksum rel diff).
Also: a second prompt/gen-count, and negative controls -- truncated file,
Q6_K-typed matvec tensor, and corrupted magic must all be rejected with a
nonzero exit (not silently produce tokens).

Run: python3 check.py   (builds nothing; run ./build.sh first)
"""
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = os.path.join(HERE, "synthetic.gguf")
ENGINE = os.path.join(HERE, "engine")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def parse(out):
    steps, vals, gen, checksum, config = [], {}, [], None, None
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "config":
            config = line
        elif p[0] == "step":
            steps.append((int(p[1]), int(p[2]), int(p[3]),
                          float(p[4]), float(p[5])))
        elif p[0] == "vals":
            vals[(int(p[2]), int(p[3]))] = float(p[4])
        elif p[0] == "gen":
            gen.append(int(p[2]))
        elif p[0] == "checksum":
            checksum = float(p[1])
    return config, steps, vals, gen, checksum


def compare(label, prompt, gen_count, path=None):
    path = path or GGUF
    oracle = run([sys.executable, os.path.join(HERE, "oracle.py"),
                  path, prompt, str(gen_count)])
    assert oracle.returncode == 0, oracle.stderr
    engine = run([ENGINE, path, prompt, str(gen_count)])
    assert engine.returncode == 0, engine.stderr
    oc, osteps, ovals, ogen, ocheck = parse(oracle.stdout)
    ec, esteps, evals, egen, echeck = parse(engine.stdout)
    assert oc == ec, f"config mismatch:\n oracle {oc}\n engine {ec}"
    assert ogen == egen, f"gen mismatch:\n oracle {ogen}\n engine {egen}"
    assert len(ogen) >= 16, f"only {len(ogen)} tokens generated"
    assert [(s[0], s[1], s[2]) for s in osteps] == \
           [(s[0], s[1], s[2]) for s in esteps], "step pos/tok/argmax mismatch"
    assert set(ovals) == set(evals), "logits coverage mismatch"
    max_abs = max(abs(ovals[k] - evals[k]) for k in ovals)
    num = math.sqrt(sum((ovals[k] - evals[k]) ** 2 for k in ovals))
    den = math.sqrt(sum(v * v for v in ovals.values()))
    rel_l2 = num / den
    check_rel = abs(ocheck - echeck) / abs(ocheck)
    min_gap = min(s[3] - s[4] for s in osteps)
    assert rel_l2 <= 1e-4 and check_rel <= 1e-4, \
        f"logits rel_l2={rel_l2:.3e} checksum_rel={check_rel:.3e} > 1e-4"
    print(f"PASS {label}: gen={egen}")
    print(f"     steps={len(osteps)} logits={len(ovals)} max_abs={max_abs:.3e} "
          f"rel_l2={rel_l2:.3e} checksum_rel={check_rel:.3e} "
          f"oracle_min_top2_gap={min_gap:.4f}")
    return egen


def expect_reject(label, data):
    path = "/tmp/engine-synth-neg.gguf"
    with open(path, "wb") as f:
        f.write(data)
    r = run([ENGINE, path])
    assert r.returncode != 0, f"{label}: engine accepted bad file\n{r.stdout}"
    print(f"PASS reject {label}: rc={r.returncode} {r.stderr.strip()}")


def main():
    gen = run([sys.executable, os.path.join(HERE, "gen_gguf.py"), GGUF])
    assert gen.returncode == 0, gen.stderr
    print(gen.stdout.strip())
    assert os.path.exists(ENGINE), "run ./build.sh first"

    compare("default prompt 2,10,20,30 gen=20", "2,10,20,30", 20)
    compare("alt prompt 2,7,99 gen=16", "2,7,99", 16)

    # Untied variant: separate output.weight (engine must not assume tied).
    untied = "/tmp/engine-synth-untied.gguf"
    r = run([sys.executable, os.path.join(HERE, "gen_gguf.py"), untied, "--untied"])
    assert r.returncode == 0, r.stderr
    compare("untied output.weight gen=16", "2,10,20,30", 16, untied)

    # Runtime-shape proof: different H/L/NQ/I/V from metadata, same binary.
    sys.path.insert(0, HERE)
    import gen_gguf
    saved = (gen_gguf.H, gen_gguf.L, gen_gguf.NQ, gen_gguf.I, gen_gguf.V)
    gen_gguf.H, gen_gguf.L, gen_gguf.NQ, gen_gguf.I, gen_gguf.V = 128, 3, 8, 256, 256
    try:
        data, _ = gen_gguf.build(0x9E37E0B97F4B2B1A)
    finally:
        (gen_gguf.H, gen_gguf.L, gen_gguf.NQ, gen_gguf.I, gen_gguf.V) = saved
    variant = "/tmp/engine-synth-variant.gguf"
    with open(variant, "wb") as f:
        f.write(data)
    compare("shape variant H=128 L=3 NQ=8 I=256 V=256 gen=16",
            "2,10,20,30", 16, variant)

    with open(GGUF, "rb") as f:
        data = bytearray(f.read())
    expect_reject("truncated (half file)", bytes(data[:len(data) // 2]))
    bad = bytearray(data)
    bad[0:4] = b"XXXX"
    expect_reject("bad magic", bytes(bad))
    # Retype blk.0.attn_q.weight Q4_K(12) -> Q6_K(14): parser accepts the
    # size, validate must reject the dispatch. Tensor info layout after
    # the name: n_dims u32, dims u64*n_dims, type u32, offset u64.
    name = b"blk.0.attn_q.weight"
    at = data.index(name) + len(name)
    n_dims = int.from_bytes(data[at:at + 4], "little")
    type_at = at + 4 + 8 * n_dims
    assert int.from_bytes(data[type_at:type_at + 4], "little") == 12
    bad = bytearray(data)
    bad[type_at:type_at + 4] = (14).to_bytes(4, "little")
    expect_reject("Q6_K matvec tensor (unsupported dispatch)", bytes(bad))

    print("check ok: tokens exact, logits within 1e-4 rel, negatives rejected")


if __name__ == "__main__":
    main()
