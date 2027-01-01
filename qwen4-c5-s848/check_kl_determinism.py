#!/usr/bin/env python3
"""s848 C5 synthetic legs: KL(candidate||oracle) by prompt class +
determinism (repeat / --threads / --prefill / checkpoint-resume).

Synthetic fixture (engine-qwen4/gen_fixture.py, vocab 128); prompt
classes are token-id constructions labelled by shape, not real text
(real-file KL vs ggml is the parked pod leg, README). Candidate
binary must exist (engine-qwen4/build.sh); SKIP-clean otherwise."""
import hashlib
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ENGINE = os.path.join(ROOT, "engine-qwen4", "engine_qwen4")
sys.path.insert(0, os.path.join(ROOT, "engine-qwen4"))
import gen_fixture  # noqa: E402

CLASSES = {
    "prose": [2, 10, 20, 30, 41, 17, 88, 5],
    "code": [60, 61, 62, 10, 10, 63, 64, 65, 66, 10],
    "multilingual": [100, 101, 102, 103, 104, 105, 106, 107],
    "math": [48, 49, 50, 51, 52, 53, 54, 55, 56, 57],
    "repeated": [7] * 16,
    "long": [(i * 7 + 3) % 120 + 1 for i in range(48)],
}
GEN = 12


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"{cmd}: {r.stderr[-500:]}"
    return r.stdout


def parse(out):
    steps, vals, gen = [], {}, []
    for line in out.splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "step":
            steps.append((int(p[1]), int(p[2]), int(p[3])))
        elif p[0] == "vals":
            vals[(int(p[2]), int(p[3]))] = float(p[4])
        elif p[0] == "gen":
            gen.append(int(p[2]))
    return steps, vals, gen


def kl_by_pos(ovals, evals, vocab):
    kls = []
    for pos in sorted({p for p, _ in ovals}):
        o = [ovals[(pos, i)] for i in range(vocab)]
        e = [evals[(pos, i)] for i in range(vocab)]
        def logsm(v):
            mx = max(v)
            lse = mx + math.log(sum(math.exp(x - mx) for x in v))
            return [x - lse for x in v]
        lo, le = logsm(o), logsm(e)
        kls.append(sum(math.exp(a) * (a - b) for a, b in zip(lo, le)))
    return kls


def main():
    if not os.path.exists(ENGINE):
        print("SKIP C5 KL/determinism: candidate binary absent "
              "(build engine-qwen4/build.sh first)")
        return 0
    tmp = tempfile.mkdtemp(prefix="qwen4-c5-")
    data, _ = gen_fixture.build()
    fixture = os.path.join(tmp, "main.gguf")
    open(fixture, "wb").write(data)

    means = {}
    for label, prompt in CLASSES.items():
        p = ",".join(map(str, prompt))
        osteps, ovals, ogen = parse(run(
            [sys.executable, os.path.join(ROOT, "engine-qwen4",
                                          "oracle.py"),
             fixture, p, str(GEN)]))
        esteps, evals, egen = parse(run([ENGINE, fixture, p, str(GEN)]))
        assert ogen == egen, (label, ogen, egen)
        vocab = len({i for _, i in ovals})
        kls = kl_by_pos(ovals, evals, vocab)
        max_abs = max(abs(ovals[k] - evals[k]) for k in ovals)
        means[label] = sum(kls) / len(kls)
        assert means[label] < 1e-6, (label, means[label])
        assert max_abs <= 1e-4, (label, max_abs)
        print(f"PASS KL class {label}: mean={means[label]:.3e} "
              f"max_pos={max(kls):.3e} max|dlogit|={max_abs:.3e} "
              f"gen exact {len(egen)}")
    worst = max(means.values())
    assert worst <= 10 * max(means["prose"], 1e-12), means
    print(f"PASS KL no class >10x prose (worst/prose="
          f"{worst / max(means['prose'], 1e-12):.2f})")

    prompt = ",".join(map(str, CLASSES["long"]))
    base = run([ENGINE, fixture, prompt, "16"])
    digest = hashlib.sha256(base.encode()).hexdigest()[:12]
    assert run([ENGINE, fixture, prompt, "16"]) == base
    print(f"PASS determinism repeat bitwise sha256[:12]={digest}")
    for t in (1, 2, 4):
        out = run([ENGINE, fixture, prompt, "16", "--threads", str(t)])
        assert out == base, f"threads {t} differs"
    print("PASS determinism --threads 1/2/4 bitwise == default")
    assert run([ENGINE, fixture, prompt, "16", "--prefill"]) == base
    print("PASS determinism --prefill bitwise == decode")

    ckpt = os.path.join(tmp, "ckpt.bin")
    run([ENGINE, fixture, prompt, "16", "--checkpoint", ckpt,
         "--stop-after-emits", "6"])
    assert os.path.exists(ckpt) and os.path.getsize(ckpt) > 0
    resumed = run([ENGINE, fixture, prompt, "16", "--resume", ckpt])
    _, _, base_gen = parse(base)
    _, _, resumed_gen = parse(resumed)
    assert resumed_gen == base_gen, (resumed_gen, base_gen)
    print(f"PASS checkpoint/resume gen ids == uninterrupted "
          f"({len(base_gen)} ids, ckpt {os.path.getsize(ckpt)} B)")
    print("check ok: C5 KL-by-class + determinism synthetic legs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
