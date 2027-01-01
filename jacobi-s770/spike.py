#!/usr/bin/env python3
"""s770 Jacobi n-gram pool: offline acceptance + exactness (see README).

Arms (k=3, exact verify, teacher-forced oracle as s774): single (latest
continuation), poolP (P distinct recent continuations), jacobiT (pool of
guesses over T Jacobi iterations, n-gram predictor proxy). Verify cost
c(m), m=1+trie nodes: conservative/optimistic from s786 [VM t1].
"""
import glob, os, random, re, time
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "s774", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "..", "lookup-s774", "spike.py"))
_s774 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_s774)
corpora = _s774.corpora  # identical corpora to s774

K = 3
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def c_cons(m):  # s786 compute-adjusted: c1=1 c3=1.36 c5=2.26
    if m <= 3: return 1.0 + 0.18 * (m - 1)
    return 1.36 + 0.45 * (m - 3)

def c_opt(m):  # s786 VNNI synthetic: c3=1 c5=1.61 c9=2.55
    if m <= 3: return 1.0
    if m <= 5: return 1.0 + 0.305 * (m - 3)
    return 1.61 + 0.235 * (m - 5)


class Index:
    """ngram -> list of starts (ascending) with k following tokens in hist."""
    def __init__(self, hist, n):
        self.hist, self.n, self.map = hist, n, {}
        self.add(0, len(hist))

    def add(self, old, new):
        h, n = self.hist, self.n
        for s in range(max(0, old - n - K + 1), new - n - K + 1):
            self.map.setdefault(tuple(h[s:s + n]), []).append(s)

    def continuations(self, ctx, limit=8):
        """Up to `limit` distinct continuations, most recent first
        (scan capped at 400 recent starts; pool arms need <=8)."""
        out, seen = [], set()
        for s in reversed(self.map.get(tuple(ctx[-self.n:]), [])[-400:]):
            c = tuple(self.hist[s + self.n:s + self.n + K])
            if c not in seen:
                seen.add(c); out.append(c)
                if len(out) >= limit:
                    break
        return out

    def predict_next(self, ctx):
        starts = self.map.get(tuple(ctx[-self.n:]))
        return None if not starts else self.hist[starts[-1] + self.n]


def pool_for(arm, idx, hist):
    conts = idx.continuations(hist)
    if not conts:
        return [], 0
    if arm == "single":
        return conts[:1], 0
    if arm.startswith("pool"):
        return conts[:int(arm[4:])], 0
    T = int(arm[6:])  # jacobiT
    guess, pool, collapsed = list(conts[0]), [], 0
    for it in range(T):
        if tuple(guess) not in pool:
            pool.append(tuple(guess))
        new = []
        for i in range(K):
            p = idx.predict_next(hist[-idx.n:] + guess[:i])
            new.append(guess[i] if p is None else p)
        if new == guess:
            collapsed = 1
            break
        guess = new
    return pool, collapsed


def run(prompt, target, n, arm):
    hist = list(prompt)
    idx = Index(hist, n)
    emitted = passes = drafts = accepted = nodes = collapsed = 0
    cost_c = cost_o = 0.0
    t0 = time.perf_counter()
    while emitted < len(target):
        passes += 1
        pool, col = pool_for(arm, idx, hist)
        collapsed += col
        if not pool:
            take, cost_c, cost_o = 1, cost_c + 1.0, cost_o + 1.0
        else:
            drafts += 1
            trie = set()
            for cand in pool:
                for i in range(1, K + 1):
                    trie.add(cand[:i])
            m = 1 + len(trie)
            nodes += m
            cost_c += c_cons(m); cost_o += c_opt(m)
            def match(cand):
                i = 0
                while i < K and emitted + i < len(target) and cand[i] == target[emitted + i]:
                    i += 1
                return i
            a = max(match(c) for c in pool)
            accepted += a
            take = min(a + 1, len(target) - emitted)
        old = len(hist)
        hist.extend(target[emitted:emitted + take])
        emitted += take
        idx.add(old, len(hist))
    dt = time.perf_counter() - t0
    assert hist[len(prompt):] == list(target), "exactness violated"
    return dict(tokens=len(target), passes=passes, drafts=drafts,
                accepted=accepted, nodes=nodes, collapsed=collapsed,
                cost_c=cost_c, cost_o=cost_o, ms=1000 * dt / passes)


def selftest():
    rng = random.Random(770)
    for _ in range(200):
        hist = [rng.randrange(4) for _ in range(rng.randrange(5, 60))]
        target = [rng.randrange(4) for _ in range(20)]
        for arm in ("single", "pool4", "pool8", "jacobi3", "jacobi5"):
            assert run(hist, target, 2, arm)["tokens"] == 20
    rep = [1, 2, 3, 4] * 60
    r = run(rep[:120], rep[120:], 3, "jacobi3")
    assert r["accepted"] / max(1, r["drafts"] * K) > 0.9, r
    print("selftest OK: 200x5 arms exact, repetitive jacobi alpha=%.3f"
          % (r["accepted"] / (r["drafts"] * K)))


if __name__ == "__main__":
    selftest()
    prose, code, structured, _copy = corpora()
    for name, seqs in [("prose", prose), ("code", code), ("jsonl", structured)]:
        for n in (2, 3):
            for arm in ("single", "pool4", "pool8", "jacobi3", "jacobi5"):
                agg = dict(tokens=0, passes=0, drafts=0, accepted=0, nodes=0, collapsed=0)
                cc = co = ms = 0.0
                for prompt, target in seqs:
                    r = run(prompt, target, n, arm)
                    for key in agg: agg[key] += r[key]
                    cc += r["cost_c"]; co += r["cost_o"]; ms += r["ms"] * r["passes"]
                d = max(1, agg["drafts"])
                print("%-6s n=%d %-8s tgt=%6d cover=%5.1f%% alpha=%.3f emit/draft=%.2f "
                      "mean_m=%.1f est_cons=%.3f est_opt=%.3f collapse=%.0f%% ms/pass=%.3f"
                      % (name, n, arm, agg["tokens"], 100 * agg["drafts"] / agg["passes"],
                         agg["accepted"] / (d * K), (agg["accepted"] + agg["drafts"]) / d,
                         agg["nodes"] / d, agg["tokens"] / cc, agg["tokens"] / co,
                         100 * agg["collapsed"] / d, ms / agg["passes"]))
