#!/usr/bin/env python3
"""s776 adaptive-k vs best-fixed-k simulation. See README hypotheses (committed first)."""
import numpy as np, json, math

N, SEEDS, MAXK = 200_000, 8, 8
C_CLIFF = [1.0, 1.178, 1.356, 1.534, 3.537]          # s671 measured c3,c4; c1,c2 interp
C_LIN   = [1.0 + 0.178*k for k in range(9)]          # sensitivity: no cliff
C_DRAFT = [c + 0.05*k for k, c in enumerate(C_CLIFF)]# sensitivity: draft cost/token

def best_k(alpha, costs):
    e, bk, bv = 1.0, 0, 1.0/costs[0]
    for k in range(1, len(costs)):
        e += alpha**k
        if e/costs[k] > bv + 1e-12: bk, bv = k, e/costs[k]
    return bk

def regime_alpha(rng, alphas, dwell):
    if dwell is None: return np.full(N, alphas[0])
    a = np.empty(N); cur = rng.integers(len(alphas)); i = 0
    while i < N:
        gap = min(N - i, rng.geometric(1.0/dwell))
        a[i:i+gap] = alphas[cur]; i += gap
        cur = rng.choice([j for j in range(len(alphas)) if j != cur])
    return a

def run_seed(seed, alphas, dwell):
    rng = np.random.default_rng(seed)
    alpha = regime_alpha(rng, alphas, dwell)
    u = rng.random((N, MAXK), dtype=np.float32)
    rej = u >= alpha[:, None]
    r = np.where(rej.any(1), rej.argmax(1), MAXK)    # first-reject index, MAXK=none
    return alpha, r

def fixed_tp(r, k, costs):
    return float((np.minimum(r, k) + 1).sum() / (N * costs[k]))

def oracle_tp(alpha, r, costs):
    ks = np.array([best_k(a, costs) for a in sorted(set(alpha.tolist()))])
    lut = {a: best_k(a, costs) for a in set(alpha.tolist())}
    k = np.array([lut[a] for a in alpha])
    return float((np.minimum(r, k) + 1).sum() / np.array(costs)[k].sum())

def adaptive_tp(r, costs, beta, estimator="first", probe=16):
    # estimator="attempt": EWMA over every attempted token. BIASED under prefix
    # censoring (the rejecting attempt is always observed, later accepts are
    # censored): E[accepts]/E[attempts] < alpha, h collapses, k=0 absorbing.
    # estimator="first": EWMA over first draft token only (always attempted
    # when k>=1, Bernoulli(alpha), unbiased) + forced k=1 probe every `probe`
    # rounds when k=0 chosen, else no data ever arrives again.
    rl = r.tolist(); h = 0.45; emit = 0; cost = 0.0; kmax = len(costs) - 1
    omb = 1.0 - beta
    for t, ri in enumerate(rl):
        # argmax_k E[emit|k,h]/c(k)
        e, bk, bv, p = 1.0, 0, 1.0/costs[0], 1.0
        for k in range(1, kmax + 1):
            p *= h; e += p
            v = e / costs[k]
            if v > bv + 1e-12: bk, bv = k, v
        if bk == 0 and estimator == "first" and t % probe == 0: bk = 1
        a = ri if ri < bk else bk                    # accepted prefix
        emit += a + 1; cost += costs[bk]
        if bk and estimator == "attempt":
            h = 1.0 - (1.0 - h) * omb**a            # a accepts, EWMA closed form
            if ri < bk: h *= omb                     # then the rejecting attempt
        elif bk:                                     # first-token outcome
            h += beta * ((1.0 if ri >= 1 else 0.0) - h)
    return emit / cost

def scenario(name, alphas, dwell, costs=C_CLIFF, betas=(0.02, 0.05, 0.1, 0.2)):
    per = {f"fixed{k}": [] for k in range(len(costs))}
    per["oracle"] = []
    for b in betas: per[f"adapt{b}"] = []
    per["adapt_attempt0.05"] = []
    for s in range(SEEDS):
        alpha, r = run_seed(776_000 + s, alphas, dwell)
        for k in range(len(costs)): per[f"fixed{k}"].append(fixed_tp(r, k, costs))
        per["oracle"].append(oracle_tp(alpha, r, costs))
        for b in betas: per[f"adapt{b}"].append(adaptive_tp(r, costs, b))
        per["adapt_attempt0.05"].append(adaptive_tp(r, costs, 0.05, "attempt"))
    mean = {k: float(np.mean(v)) for k, v in per.items()}
    bf = max((k for k in mean if k.startswith("fixed")), key=lambda k: mean[k])
    out = {"scenario": name, "mean_tp": mean, "best_fixed": bf, "ratio_vs_best_fixed": {}}
    for k, v in per.items():
        ratios = np.array(v) / np.array(per[bf])
        out["ratio_vs_best_fixed"][k] = {
            "mean": float(ratios.mean()),
            "ci95_half": float(1.96 * ratios.std(ddof=1) / math.sqrt(SEEDS))}
    return out

if __name__ == "__main__":
    # H5 analytic validation, homogeneous alpha=0.45
    alpha, r = run_seed(1, [0.45], None)
    val = {k: (fixed_tp(r, k, C_CLIFF),
               sum(0.45**i for i in range(k+1)) / C_CLIFF[k]) for k in range(5)}
    print("H5 sim vs analytic:", {k: (round(a,4), round(b,4)) for k,(a,b) in val.items()})
    assert all(abs(a-b)/b < 0.005 for a, b in val.values())
    res = [
        scenario("primary dwell=100 a={.1,.4,.8}", [0.1,0.4,0.8], 100),
        scenario("homogeneous a=0.45", [0.45], None),
        scenario("fast dwell=5", [0.1,0.4,0.8], 5),
        scenario("slow dwell=1000", [0.1,0.4,0.8], 1000),
        scenario("sens draft0.05/tok dwell=100", [0.1,0.4,0.8], 100, C_DRAFT, (0.05,)),
        scenario("sens linear-c k<=8 dwell=100", [0.1,0.4,0.8], 100, C_LIN, (0.05,)),
        scenario("sens milder a={.25,.45,.65} dwell=100", [0.25,0.45,0.65], 100, C_CLIFF, (0.05,)),
    ]
    for o in res:
        print(f"\n{o['scenario']}  best_fixed={o['best_fixed']} tp={o['mean_tp'][o['best_fixed']]:.4f}")
        for k, v in o["ratio_vs_best_fixed"].items():
            if k.startswith("fixed") and k != o["best_fixed"]: continue
            print(f"  {k:10s} tp={o['mean_tp'][k]:.4f} ratio={v['mean']:.4f} +- {v['ci95_half']:.4f}")
    json.dump(res, open("adaptk-s776/results.json", "w"), indent=1)
