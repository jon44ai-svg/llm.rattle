#!/usr/bin/env python3
"""s775 suffix-automaton drafter: offline acceptance + exactness.

SAM over prompt+output history; longest suffix (<=MAXL) with an earlier
occurrence drafts the k tokens that followed that occurrence. Verify =
longest common prefix vs true next tokens + 1 bonus token (exact).
Teacher-forced corpus continuation is the greedy-oracle target: an upper
bound on live acceptance. Cost model c(3)=1.534 [VM t1] from s671.
"""
import glob, os, random, re, time

K, MAXL, C3 = 3, 32, 1.534
TOK = re.compile(r"\w+|[^\w\s]")


class SAM:
    """States: link, length, next{}, earliest endpos."""

    def __init__(self, s):
        self.link, self.length, self.next, self.end = [-1], [0], [{}], [10**9]
        last = 0
        for i, c in enumerate(s):
            cur = len(self.length)
            self.length.append(self.length[last] + 1)
            self.link.append(0); self.next.append({}); self.end.append(i)
            p = last
            while p != -1 and c not in self.next[p]:
                self.next[p][c] = cur; p = self.link[p]
            if p == -1:
                self.link[cur] = 0
            else:
                q = self.next[p][c]
                if self.length[p] + 1 == self.length[q]:
                    self.link[cur] = q
                else:
                    clone = len(self.length)
                    self.length.append(self.length[p] + 1)
                    self.next.append(dict(self.next[q]))
                    self.link.append(self.link[q]); self.end.append(self.end[q])
                    while p != -1 and self.next[p].get(c) == q:
                        self.next[p][c] = clone; p = self.link[p]
                    self.link[q] = self.link[cur] = clone
            last = cur

    def draft(self, hist, m, k=K):
        """Longest suffix match >=m with occurrence ending <= n-1-k
        (draft tokens inside history); return following k tokens or None."""
        n = len(hist)
        for L in range(min(MAXL, n - 1), m - 1, -1):
            v = 0
            for c in hist[n - L:]:
                v = self.next[v].get(c, -1)
                if v == -1:
                    break
            if v != -1 and self.end[v] <= n - 1 - k and self.end[v] - L + 1 >= 0:
                e = self.end[v]
                return hist[e + 1:e + 1 + k]
        return None


def run(tokens, m):
    """Prompt = first half; emit rest via draft/verify passes."""
    split = len(tokens) // 2
    hist, target = list(tokens[:split]), tokens[split:]
    emitted, passes, drafts, accepted, cost = [], 0, 0, 0, 0.0
    t0 = time.perf_counter()
    while len(emitted) < len(target):
        d = SAM(hist).draft(hist, m)
        passes += 1
        if d is None:
            take = 1; cost += 1.0
        else:
            drafts += 1; cost += C3
            a = 0
            while a < K and len(emitted) + a < len(target) and d[a] == target[len(emitted) + a]:
                a += 1
            accepted += a
            take = min(a + 1, len(target) - len(emitted))  # + bonus token
        emitted.extend(target[len(emitted):len(emitted) + take])
        hist.extend(target[len(hist) - split:len(hist) - split + take])
    dt = time.perf_counter() - t0
    assert emitted == target, "exactness violated"
    return dict(tokens=len(target), passes=passes, drafts=drafts,
                accepted=accepted, alpha=accepted / max(1, drafts * K),
                emit_per_draft=(accepted + drafts) / max(1, drafts),
                speedup=len(target) / cost, draft_ms=1000 * dt / passes)


def brute_draft(hist, m, k=K):
    n = len(hist)
    for L in range(min(MAXL, n - 1), m - 1, -1):
        suf = hist[n - L:]
        for e in range(L - 1, n - k):  # earliest endpos first, e<=n-1-k
            if hist[e - L + 1:e + 1] == suf:
                return hist[e + 1:e + 1 + k]
    return None


def selftest():
    rng = random.Random(775)
    for _ in range(300):  # SAM draft == brute-force draft
        hist = [rng.randrange(4) for _ in range(rng.randrange(5, 60))]
        for m in (2, 3):
            assert SAM(hist).draft(hist, m) == brute_draft(hist, m), (hist, m)
    rep = [1, 2, 3, 4] * 60  # perfectly repetitive: near-full acceptance
    r = run(rep, 3)
    assert r["alpha"] > 0.9 and r["speedup"] > 2.0, r
    print("selftest OK: 300 SAM==brute, repetitive alpha=%.3f speedup=%.3f"
          % (r["alpha"], r["speedup"]))


if __name__ == "__main__":
    selftest()
    here = os.path.dirname(os.path.abspath(__file__))
    texts = {}
    for p in sorted(glob.glob(os.path.join(here, "..", "bench-perplexity", "corpus", "*.txt"))):
        texts[os.path.basename(p)] = TOK.findall(open(p).read().lower())
    for m in (2, 3, 4, 5):
        agg = dict(tokens=0, passes=0, drafts=0, accepted=0)
        cost = 0.0; ms = []
        for name, toks in texts.items():
            r = run(toks, m)
            for key in agg: agg[key] += r[key]
            cost += r["tokens"] / r["speedup"]; ms.append(r["draft_ms"])
            if m == 3:
                print(f"  m=3 {name:28s} tgt={r['tokens']:5d} draft%={100*r['drafts']/r['passes']:5.1f} "
                      f"alpha={r['alpha']:.3f} emit/draft={r['emit_per_draft']:.2f} speedup={r['speedup']:.3f}")
        print(f"m={m} TOTAL tgt={agg['tokens']} passes={agg['passes']} drafts={agg['drafts']} "
              f"({100*agg['drafts']/agg['passes']:.1f}%) alpha={agg['accepted']/max(1,agg['drafts']*K):.3f} "
              f"emit/draft={(agg['accepted']+agg['drafts'])/max(1,agg['drafts']):.2f} "
              f"est_speedup={agg['tokens']/cost:.3f} draft_ms/pass~{sum(ms)/len(ms):.2f}")
