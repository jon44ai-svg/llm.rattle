#!/usr/bin/env python3
"""s774 prompt-lookup drafter: offline acceptance + exactness.

PLD: last n history tokens -> most recent earlier occurrence in
prompt+generated history -> draft following k=3 tokens -> exact verify
(longest matching prefix + 1 bonus token). Teacher-forced oracle target
(upper bound on live acceptance). Cost c(3)=1.534 [VM t1] from s671.
Corpora: prose control (s775 replication), code continuation, structured
JSONL, prompt-copy edit fixture (synthetic, labelled). See README.md.
"""
import collections, glob, os, random, re, time

K, C3 = 3, 1.534
TOK = re.compile(r"\w+|[^\w\s]")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")


def run(prompt, target, n):
    """Emit target via PLD draft/verify passes; assert exactness."""
    hist = list(prompt)
    index = {}  # ngram tuple -> latest start with draft fully in hist

    def add_eligible(old_len, new_len):
        for s in range(max(0, old_len - n - K + 1), new_len - n - K + 1):
            index[tuple(hist[s:s + n])] = s

    add_eligible(0, len(hist))
    emitted = passes = drafts = accepted = 0
    cost = 0.0
    t0 = time.perf_counter()
    while emitted < len(target):
        passes += 1
        pos = index.get(tuple(hist[-n:])) if len(hist) >= n else None
        if pos is None:
            take, cost = 1, cost + 1.0
        else:
            drafts += 1
            cost += C3
            draft = hist[pos + n:pos + n + K]
            a = 0
            while a < K and emitted + a < len(target) and draft[a] == target[emitted + a]:
                a += 1
            accepted += a
            take = min(a + 1, len(target) - emitted)  # + bonus token
        old = len(hist)
        hist.extend(target[emitted:emitted + take])
        emitted += take
        add_eligible(old, len(hist))
    dt = time.perf_counter() - t0
    assert hist[len(prompt):] == list(target), "exactness violated"
    return dict(tokens=len(target), passes=passes, drafts=drafts,
                accepted=accepted, cost=cost, ms=1000 * dt / passes)


def brute_draft(hist, n):
    suf, best = hist[-n:], None
    for s in range(len(hist) - n - K + 1):
        if hist[s:s + n] == suf:
            best = s
    return None if best is None else hist[best + n:best + n + K]


def selftest():
    rng = random.Random(774)
    for _ in range(300):  # incremental index == brute-force latest match
        hist = [rng.randrange(4) for _ in range(rng.randrange(5, 60))]
        target = [rng.randrange(4) for _ in range(20)]
        for n in (2, 3):
            r = run(hist, target, n)  # exactness asserted inside
            assert r["tokens"] == 20
        # direct draft equivalence on the final history
        n = 3
        idx = {}
        for s in range(len(hist) - n - K + 1):
            idx[tuple(hist[s:s + n])] = s
        pos = idx.get(tuple(hist[-n:]))
        got = None if pos is None else hist[pos + n:pos + n + K]
        assert got == brute_draft(hist, n), (hist, got)
    rep = [1, 2, 3, 4] * 60
    r = run(rep[:120], rep[120:], 3)
    alpha = r["accepted"] / max(1, r["drafts"] * K)
    assert alpha > 0.9 and r["tokens"] / r["cost"] > 2.0, r
    print("selftest OK: 300 index==brute + exact, repetitive alpha=%.3f speedup=%.3f"
          % (alpha, r["tokens"] / r["cost"]))


def split_half(toks):
    return toks[:len(toks) // 2], toks[len(toks) // 2:]


def corpora():
    prose = [split_half(TOK.findall(open(p).read().lower()))
             for p in sorted(glob.glob(os.path.join(ROOT, "bench-perplexity/corpus/*.txt")))]
    code_files = [os.path.join(ROOT, "bench/harness/harness.py")] + \
        [p for p in sorted(glob.glob(os.path.join(ROOT, "tools/*.py")))
         if os.path.getsize(p) > 4000]
    code_toks = [TOK.findall(open(p).read()) for p in code_files]
    code = [split_half(t) for t in code_toks if len(t) > 400]
    lines = open(os.path.join(ROOT, ".kanban/items.jsonl")).readlines()[:1500]
    structured = [split_half(TOK.findall("".join(lines)))]
    copy = []
    for toks in code_toks:
        if len(toks) < 3000:
            continue
        chunk = toks[500:2500]
        words = [t for t in chunk if t.isidentifier() and len(t) >= 3]
        top = collections.Counter(words).most_common(1)[0][0]
        target, edits = [], 0
        for t in chunk:
            if t == top:
                target.append(t + "2"); edits += 1
            elif t.isdigit():
                target.append(str(int(t) + 1)); edits += 1
            else:
                target.append(t)
        copy.append((chunk, target, edits / len(chunk)))
    return prose, code, structured, copy


if __name__ == "__main__":
    selftest()
    prose, code, structured, copy = corpora()
    print("copy fixture: %d chunks, edit fraction %.3f"
          % (len(copy), sum(c[2] for c in copy) / len(copy)))
    sets = [("prose-control", prose), ("code-continuation", code),
            ("structured-jsonl", structured),
            ("prompt-copy-edit", [(c[0], c[1]) for c in copy])]
    for name, seqs in sets:
        for n in (2, 3, 4, 5):
            agg = dict(tokens=0, passes=0, drafts=0, accepted=0)
            cost = ms = 0.0
            for prompt, target in seqs:
                r = run(prompt, target, n)
                for key in agg:
                    agg[key] += r[key]
                cost += r["cost"]; ms += r["ms"] * r["passes"]
            d = max(1, agg["drafts"])
            print("%-18s n=%d tgt=%6d cover=%5.1f%% alpha=%.3f emit/draft=%.2f "
                  "est_speedup=%.3f py_ms/pass=%.3f"
                  % (name, n, agg["tokens"], 100 * agg["drafts"] / agg["passes"],
                     agg["accepted"] / (d * K), (agg["accepted"] + agg["drafts"]) / d,
                     agg["tokens"] / cost, ms / agg["passes"]))
