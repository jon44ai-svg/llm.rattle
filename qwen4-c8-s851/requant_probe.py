#!/usr/bin/env python3
"""Logit std ~3 (realistic spread; flat logits make KL/flips meaningless).

C8 (s851) requant/ternary KL-gated probe, synthetic.

Pre-registered gate (plan C8): mean KL <= 0.07 vs BF16-class
reference, top-1 flips <= 3%. Dense requant died at 1.7B (KL
0.141). Here: MoE-expert-like matrices (Gaussian + low-rank +
outlier rows), requantised ternary / 2-bit / 3-bit per-row with
optimal scale search, logits vs reference over seeded inputs.
Synthetic only: a PASS would justify a real-weights probe on a
Jon-approved pod; a FAIL kills requant without spend.
"""
import math
import random

GATE_KL, GATE_FLIP = 0.07, 0.03


def _softmax(z):
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def _requant_row(row, levels):
    """levels: sorted codebook multipliers; scale by grid search."""
    best = None
    amax = max(abs(v) for v in row) or 1.0
    for si in range(20, 161):
        scale = amax * si / 100.0 / max(levels)
        err, q = 0.0, []
        for v in row:
            c = min(levels, key=lambda lv: abs(v - scale * lv))
            q.append(scale * c)
            err += (v - scale * c) ** 2
        if best is None or err < best[0]:
            best = (err, q)
    return best[1]


def probe(rows=256, cols=512, inputs=64, seed=851):
    rng = random.Random(seed)
    # expert-like: low-rank signal + Gaussian + 2% outlier rows
    u = [[rng.gauss(0, 1) for _ in range(8)] for _ in range(rows)]
    v = [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(8)]
    W = []
    for r in range(rows):
        gain = 6.0 if rng.random() < 0.02 else 1.0
        W.append([gain * (0.8 * sum(u[r][k] * v[k][c] for k in range(8))
                          + rng.gauss(0, 2.0)) for c in range(cols)])
    X = [[rng.gauss(0, 1 / math.sqrt(cols)) for _ in range(cols)]
         for _ in range(inputs)]
    ref = [[sum(W[r][c] * x[c] for c in range(cols))
            for r in range(rows)] for x in X]
    out = {}
    for name, levels in [("ternary", [-1, 0, 1]),
                         ("2bit", [-1.5, -0.5, 0.5, 1.5]),
                         ("3bit", [i - 3.5 for i in range(8)])]:
        Q = [_requant_row(row, levels) for row in W]
        kls, flips = [], 0
        for i, x in enumerate(X):
            z = [sum(Q[r][c] * x[c] for c in range(cols))
                 for r in range(rows)]
            p, q = _softmax(ref[i]), _softmax(z)
            kls.append(sum(pi * math.log(pi / qi)
                           for pi, qi in zip(p, q)))
            flips += max(range(rows), key=lambda r: ref[i][r]) != \
                max(range(rows), key=lambda r: z[r])
        out[name] = {"mean_kl": sum(kls) / len(kls),
                     "flip_rate": flips / inputs,
                     "gate": "PASS" if sum(kls) / len(kls) <= GATE_KL
                     and flips / inputs <= GATE_FLIP else "FAIL(kill)"}
    return out


if __name__ == "__main__":
    for k, v in probe().items():
        print(k, f"meanKL={v['mean_kl']:.4f} flips={v['flip_rate']:.3f}",
              v["gate"], f"(gate KL<={GATE_KL} flips<={GATE_FLIP})")
