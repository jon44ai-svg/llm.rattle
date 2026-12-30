#!/usr/bin/env python3
"""Self-test gate for the s726 qwen4exp trunk candidate (synthetic).

Cases = README hypotheses H1-H7: main separate real-type fixture vs
f64 oracle, all-F32 fixture vs s115 model.py directly, merged ==
separate bitwise, --prefill == decode bitwise (incl. 37-token
prompt), --no-ple/--dense-qsa variants vs oracle (+ dense differs
from QSA), named rejects, run-time sanity. Builds nothing; run
./build.sh first.
"""
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "engine_qwen4")
sys.path.insert(0, HERE)
import gen_fixture  # noqa: E402

TMP = tempfile.mkdtemp(prefix="engine-qwen4-check-")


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


def fixture(name, **kw):
    data, _ = gen_fixture.build(**kw)
    path = os.path.join(TMP, name)
    with open(path, "wb") as f:
        f.write(data)
    return path


def engine(path, prompt, gen_count, extra=()):
    r = run([ENGINE, path, prompt, str(gen_count), *extra])
    assert r.returncode == 0, r.stderr
    return r.stdout


def compare_oracle(label, path, prompt, gen_count):
    oracle = run([sys.executable, os.path.join(HERE, "oracle.py"),
                  path, prompt, str(gen_count)])
    assert oracle.returncode == 0, oracle.stderr
    oc, osteps, ovals, ogen, ocheck = parse(oracle.stdout)
    ec, esteps, evals, egen, echeck = parse(engine(path, prompt, gen_count))
    assert oc == ec, f"config mismatch:\n oracle {oc}\n engine {ec}"
    assert ogen == egen, f"gen mismatch:\n oracle {ogen}\n engine {egen}"
    assert [(s[0], s[1], s[2]) for s in osteps] == \
           [(s[0], s[1], s[2]) for s in esteps], "step pos/tok/argmax mismatch"
    assert set(ovals) == set(evals), "logits coverage mismatch"
    max_abs = max(abs(ovals[k] - evals[k]) for k in ovals)
    check_rel = abs(ocheck - echeck) / abs(ocheck)
    assert max_abs <= 1e-4, f"max|dlogit| {max_abs:.3e} > 1e-4"
    assert check_rel <= 1e-4, f"checksum rel {check_rel:.3e} > 1e-4"
    print(f"PASS {label}: gen={egen}")
    print(f"     steps={len(osteps)} logits={len(ovals)} "
          f"max_abs={max_abs:.3e} checksum_rel={check_rel:.3e} "
          f"oracle_min_top2_gap={min(s[3] - s[4] for s in osteps):.4f}")
    return egen, evals


def expect_reject(label, data, needle):
    path = os.path.join(TMP, "neg.gguf")
    with open(path, "wb") as f:
        f.write(data)
    r = run([ENGINE, path, "2,10,20,30", "4"])
    assert r.returncode != 0, f"{label}: engine accepted bad file\n{r.stdout}"
    assert needle in r.stderr, f"{label}: stderr {r.stderr!r} lacks {needle!r}"
    assert "gen " not in r.stdout, f"{label}: tokens printed on reject"
    print(f"PASS reject {label}: rc={r.returncode} {r.stderr.strip()}")


def main():
    assert os.path.exists(ENGINE), "run ./build.sh first"
    main_gguf = fixture("main.gguf")
    f32_gguf = fixture("all-f32.gguf", all_f32=True)
    merged_gguf = fixture("merged.gguf", merged=True, all_f32=True)
    nople_gguf = fixture("no-ple.gguf", ple=False)
    dense_gguf = fixture("dense-qsa.gguf", qsa=False)
    print(f"fixtures in {TMP}")

    # H1 main fixture vs oracle (+ H7 run-time sanity)
    t0 = time.time()
    gen, main_vals = compare_oracle(
        "H1 main separate real-type forms gen=20", main_gguf, "2,10,20,30", 20)
    elapsed = time.time() - t0
    assert len(gen) == 20
    print(f"     H1+H7 wall (oracle+engine) {elapsed:.2f}s")
    compare_oracle("H1 alt prompt 2,7,99 gen=16", main_gguf, "2,7,99", 16)

    # H2 all-F32 vs s115 model.py directly
    sys.path.insert(0, os.path.join(HERE, "..", "archive",
                                    "qwen4-synth-s115"))
    import model as s115
    m = s115.Model(dict(hc_low_rank=32, ple_heads_per=1, ple_head_dim=32))
    ec, esteps, evals, egen, _ = parse(engine(f32_gguf, "2,10,20,30", 20))
    feed = [2, 10, 20, 30] + egen[:-1]
    state = m.new_state()
    max_abs = 0.0
    for pos, tok in enumerate(feed):
        logits = m.step(tok, state)
        argmax = max(range(len(logits)), key=lambda i: (logits[i], -i))
        assert argmax == esteps[pos][2], \
            f"s115 argmax mismatch at pos {pos}: {argmax} vs {esteps[pos][2]}"
        for i, v in enumerate(logits):
            max_abs = max(max_abs, abs(v - evals[(pos, i)]))
    assert max_abs <= 1e-4, f"s115 max|dlogit| {max_abs:.3e} > 1e-4"
    print(f"PASS H2 all-F32 vs s115 model.py: argmax exact "
          f"{len(feed)} steps, max_abs={max_abs:.3e}, gen={egen}")

    # H3 merged == separate bitwise
    sep = engine(f32_gguf, "2,10,20,30", 20)
    mer = engine(merged_gguf, "2,10,20,30", 20)
    assert sep == mer, "merged output differs from separate"
    print("PASS H3 merged forms == separate forms bitwise (all-F32)")

    # H4 prefill == decode bitwise
    dec = engine(main_gguf, "2,10,20,30", 20)
    pre = engine(main_gguf, "2,10,20,30", 20, ("--prefill",))
    assert dec == pre, "prefill output differs from decode"
    p37 = ",".join(str((i * 7 + 3) % 120 + 1) for i in range(37))
    dec37 = engine(main_gguf, p37, 8)
    pre37 = engine(main_gguf, p37, 8, ("--prefill",))
    assert dec37 == pre37, "37-token prefill output differs from decode"
    _, _, _, gen37, _ = parse(dec37)
    print(f"PASS H4 --prefill == decode bitwise (prompt 4 gen 20; "
          f"prompt 37 gen 8, gen37={gen37})")
    compare_oracle("H4 37-token prompt vs oracle gen=8", main_gguf, p37, 8)

    # H5 variants
    compare_oracle("H5 no-ple gen=16", nople_gguf, "2,10,20,30", 16)
    _, dense_vals = compare_oracle("H5 dense-qsa gen=20", dense_gguf,
                                   "2,10,20,30", 20)
    shared = set(main_vals) & set(dense_vals)
    diff = max(abs(main_vals[k] - dense_vals[k]) for k in shared)
    assert diff > 1e-3, f"dense vs QSA logits differ only {diff:.3e}"
    print(f"PASS H5 dense-QSA logits differ from QSA (max {diff:.3e}); "
          f"selection drops cells")

    # H6 guards
    with open(main_gguf, "rb") as f:
        data = bytearray(f.read())
    expect_reject("truncated (half file)", bytes(data[:len(data) // 2]),
                  "error:")
    bad = bytearray(data)
    bad[0:4] = b"XXXX"
    expect_reject("bad magic", bytes(bad), "error:")
    # Retype blk.0.ffn_gate_exps.weight Q4_K(12) -> Q6_K(14).
    name = b"blk.0.ffn_gate_exps.weight"
    at = data.index(name) + len(name)
    n_dims = int.from_bytes(data[at:at + 4], "little")
    type_at = at + 4 + 8 * n_dims
    assert int.from_bytes(data[type_at:type_at + 4], "little") == 12
    bad = bytearray(data)
    bad[type_at:type_at + 4] = (14).to_bytes(4, "little")
    expect_reject("Q6_K expert tensor (unsupported dispatch)", bytes(bad),
                  "Q6_K")
    # Rename output.weight -> unexpected tensor (head becomes tied).
    bad = bytearray(data)
    at = data.index(b"output.weight")
    bad[at:at + len(b"output.weight")] = b"output.weighx"
    expect_reject("unexpected tensor", bytes(bad), "unexpected tensor")
    # nextn_predict_layers=1 metadata (MTP not executed).
    orig_metadata = gen_fixture.metadata

    def metadata_nextn(c, m, ple=True, qsa=True):
        return orig_metadata(c, m, ple=ple, qsa=qsa) + [
            ("qwen4exp.nextn_predict_layers", gen_fixture.kv_u32(1))]

    gen_fixture.metadata = metadata_nextn
    try:
        nextn_data, _ = gen_fixture.build()
    finally:
        gen_fixture.metadata = orig_metadata
    expect_reject("nextn/MTP metadata", nextn_data, "nextn")
    # Unknown semantic key.
    bad = bytearray(data)
    at = data.index(b"qwen4exp.expert_count")
    bad[at:at + len(b"qwen4exp.expert_count")] = b"qwen4exp.expert_counx"
    expect_reject("unknown qwen4exp.* key", bytes(bad), "unknown semantic")

    print("check ok: H1-H6 pass (H7 build time in results.txt)")


if __name__ == "__main__":
    main()
