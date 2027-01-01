"""Qwen4 C9 (s852) serving mechanisms on a synthetic hybrid trunk.

Scaled stand-in for the candidate architecture: delta-net state
matrices + full-attention KV + MoE experts, greedy only. Proves the
serving gates from docs/qwen4-tier-c5-c10-plan.md C9 locally:
prefix-cache snapshot/restore bitwise, grouped-expert batching
bitwise vs single-stream, speculative verify exact, named rejects.
Synthetic numbers do not predict real Qwen4 acceptance/throughput.
"""
import hashlib, math, random, struct
from operator import mul

D, VOCAB, DK = 32, 256, 16
N_DELTA, N_EXPERT, TOPK, EOS = 2, 16, 2, 0
MODEL_ID = "qwen4-synth-c9"


class Reject(Exception):
    """Named serving reject; str(exc) is the stable reject name."""


def _mat(rng, rows, cols, scale):
    return [[rng.gauss(0.0, scale) for _ in range(cols)]
            for _ in range(rows)]


def dot(row, x):
    return sum(map(mul, row, x))


def matvec(w, x):
    return [dot(r, x) for r in w]


def grouped_matvec(w, xs):
    """Grouped matmat: weight rows outer, sequences inner.

    Per-sequence accumulation order is identical to matvec(), so
    results are bitwise identical; the win modelled is weight bytes
    read once per expert per step, not per sequence.
    """
    out = [[0.0] * len(w) for _ in xs]
    for j, row in enumerate(w):
        for i, x in enumerate(xs):
            out[i][j] = dot(row, x)
    return out


class Weights:
    def __init__(self, seed=852):
        rng = random.Random(seed)
        s = 1.0 / math.sqrt(D)
        self.emb = _mat(rng, VOCAB, D, 0.5)
        self.delta = [(_mat(rng, DK, D, s), _mat(rng, DK, D, s),
                       _mat(rng, DK, D, s), _mat(rng, D, DK, s))
                      for _ in range(N_DELTA)]
        self.attn = (_mat(rng, D, D, s), _mat(rng, D, D, s),
                     _mat(rng, D, D, s), _mat(rng, D, D, s))
        self.router = _mat(rng, N_EXPERT, D, s)
        self.experts = [(_mat(rng, D, D, s), _mat(rng, D, D, s))
                        for _ in range(N_EXPERT)]
        self.head = _mat(rng, VOCAB, D, s)


W = Weights()


class State:
    """Hybrid state: delta-net S per layer + attn KV + position."""
    __slots__ = ("s", "k", "v", "pos")

    def __init__(self):
        self.s = [[[0.0] * DK for _ in range(DK)]
                  for _ in range(N_DELTA)]
        self.k, self.v, self.pos = [], [], 0

    def snapshot(self, model_id=MODEL_ID):
        flat = [x for layer in self.s for row in layer for x in row]
        flat += [x for vec in self.k for x in vec]
        flat += [x for vec in self.v for x in vec]
        body = struct.pack("<%dd" % len(flat), *flat)
        head = ("%s|%d|%d|" % (model_id, self.pos, len(self.k))
                ).encode()
        return head + hashlib.sha256(head + body).digest() + body

    @classmethod
    def restore(cls, blob, model_id=MODEL_ID):
        try:
            parts = blob.split(b"|", 3)
            mid, pos, nkv = parts[0].decode(), int(parts[1]), int(parts[2])
            payload = parts[3]
        except Exception:
            raise Reject("corrupt_snapshot")
        if mid != model_id:
            raise Reject("cache_model_mismatch")
        head = ("%s|%d|%d|" % (mid, pos, nkv)).encode()
        digest, body = payload[:32], payload[32:]
        if hashlib.sha256(head + body).digest() != digest:
            raise Reject("corrupt_snapshot")
        n = N_DELTA * DK * DK + 2 * nkv * D
        if len(body) != 8 * n:
            raise Reject("corrupt_snapshot")
        flat = struct.unpack("<%dd" % n, body)
        st, i = cls(), 0
        for layer in range(N_DELTA):
            for r in range(DK):
                st.s[layer][r] = list(flat[i:i + DK]); i += DK
        for _ in range(nkv):
            st.k.append(list(flat[i:i + D])); i += D
        for _ in range(nkv):
            st.v.append(list(flat[i:i + D])); i += D
        st.pos = pos
        return st


def _delta(st, layer, x):
    wq, wk, wv, wo = W.delta[layer]
    q, k, v = matvec(wq, x), matvec(wk, x), matvec(wv, x)
    kn = math.sqrt(dot(k, k)) or 1.0
    k = [c / kn for c in k]
    s = st.s[layer]
    pred = [sum(s[r][c] * k[r] for r in range(DK)) for c in range(DK)]
    for r in range(DK):
        kr = 0.5 * k[r]
        row = s[r]
        for c in range(DK):
            row[c] = 0.98 * row[c] + kr * (v[c] - pred[c])
    out = [sum(s[r][c] * q[r] for r in range(DK)) for c in range(DK)]
    y = matvec(wo, out)
    return [a + b for a, b in zip(x, y)]


def _attn(st, x):
    wq, wk, wv, wo = W.attn
    q = matvec(wq, x)
    st.k.append(matvec(wk, x)); st.v.append(matvec(wv, x))
    scores = [dot(q, kk) / math.sqrt(D) for kk in st.k]
    m = max(scores)
    ex = [math.exp(s - m) for s in scores]
    tot = sum(ex)
    out = [0.0] * D
    for wgt, vv in zip(ex, st.v):
        a = wgt / tot
        for j in range(D):
            out[j] += a * vv[j]
    y = matvec(wo, out)
    return [a + b for a, b in zip(x, y)]


def _route(x):
    logits = matvec(W.router, x)
    order = sorted(range(N_EXPERT), key=lambda i: (-logits[i], i))
    top = order[:TOPK]
    m = max(logits[i] for i in top)
    ex = [math.exp(logits[i] - m) for i in top]
    tot = sum(ex)
    return [(i, e / tot) for i, e in zip(top, ex)]


def _expert(eid, x):
    w1, w2 = W.experts[eid]
    h = [c if c > 0.0 else 0.0 for c in matvec(w1, x)]
    return matvec(w2, h)


def forward(states, tokens, grouped=False, draft=False):
    """One step for each (state, token); returns logits per sequence.

    grouped=True batches MoE expert matmats across sequences;
    per-sequence results are bitwise identical either way.
    draft=True is the small draft model: first delta layer only,
    no attention, top-1 expert (shared embedding/head/router).
    """
    xs = [list(W.emb[t]) for t in tokens]
    layers = 1 if draft else N_DELTA
    for layer in range(layers):
        xs = [_delta(st, layer, x) for st, x in zip(states, xs)]
    if not draft:
        xs = [_attn(st, x) for st, x in zip(states, xs)]
    routes = [_route(x)[:1] if draft else _route(x) for x in xs]
    ys = [[None] * len(r) for r in routes]
    if grouped:
        by_expert = {}
        for i, route in enumerate(routes):
            for slot, (eid, _) in enumerate(route):
                by_expert.setdefault(eid, []).append((i, slot))
        for eid, members in by_expert.items():
            w1, w2 = W.experts[eid]
            hs = grouped_matvec(w1, [xs[i] for i, _ in members])
            hs = [[c if c > 0.0 else 0.0 for c in h] for h in hs]
            outs = grouped_matvec(w2, hs)
            for (i, slot), o in zip(members, outs):
                ys[i][slot] = o
    else:
        for i, route in enumerate(routes):
            for slot, (eid, _) in enumerate(route):
                ys[i][slot] = _expert(eid, xs[i])
    logits = []
    for i, x in enumerate(xs):
        for slot, (_, wgt) in enumerate(routes[i]):
            y = ys[i][slot]
            x = [a + wgt * b for a, b in zip(x, y)]
        logits.append(matvec(W.head, x))
    for st in states:
        st.pos += 1
    return logits


def argmax(logits):
    best = 0
    for i in range(1, len(logits)):
        if logits[i] > logits[best]:
            best = i
    return best


def prefill(state, tokens, grouped=False):
    logits = None
    for t in tokens:
        logits = forward([state], [t], grouped)[0]
    return logits


def greedy(prompt, n, state=None, logits=None):
    st = state or State()
    if logits is None:
        logits = prefill(st, prompt)
    out = []
    for _ in range(n):
        tok = argmax(logits)
        out.append(tok)
        if tok == EOS:
            break
        logits = forward([st], [tok])[0]
    return out


class PrefixCache:
    """Keyed by sha256(model_id || prefix ids); LRU byte budget."""

    def __init__(self, budget_bytes=1 << 20, model_id=MODEL_ID):
        self.budget, self.model_id = budget_bytes, model_id
        self.entries, self.bytes = {}, 0
        self.hits = self.misses = self.evictions = 0
        self._tick = 0

    @staticmethod
    def key(model_id, tokens):
        h = hashlib.sha256(model_id.encode())
        h.update(struct.pack("<%dI" % len(tokens), *tokens))
        return h.hexdigest()

    def put(self, tokens, state):
        blob = state.snapshot(self.model_id)
        if len(blob) > self.budget:
            raise Reject("snapshot_exceeds_cache_budget")
        k = self.key(self.model_id, tokens)
        if k in self.entries:
            self.bytes -= len(self.entries[k][1])
        self._tick += 1
        self.entries[k] = (tuple(tokens), blob, self._tick)
        self.bytes += len(blob)
        while self.bytes > self.budget:
            old = min(self.entries, key=lambda kk: self.entries[kk][2])
            self.bytes -= len(self.entries.pop(old)[1])
            self.evictions += 1

    def longest_prefix(self, tokens):
        """Return (prefix_len, restored_state) or (0, None)."""
        best = None
        for toks, blob, _ in self.entries.values():
            if len(toks) <= len(tokens) and \
                    tuple(tokens[:len(toks)]) == toks:
                if best is None or len(toks) > len(best[0]):
                    best = (toks, blob)
        if best is None:
            self.misses += 1
            return 0, None
        self.hits += 1
        self._tick += 1
        k = self.key(self.model_id, best[0])
        toks, blob, _ = self.entries[k]
        self.entries[k] = (toks, blob, self._tick)
        return len(best[0]), State.restore(blob, self.model_id)


def ngram_draft(context, gamma, n=3):
    """Prompt-lookup draft: last occurrence of the trailing n-gram."""
    if len(context) <= n:
        return []
    pat = context[-n:]
    for i in range(len(context) - n - 1, -1, -1):
        if context[i:i + n] == pat:
            return context[i + n:i + n + gamma]
    return []


class SmallDraft:
    """Truncated draft model sharing embedding/head (draft=True)."""

    def __init__(self, prompt):
        self.state = State()
        self.logits = None
        for t in prompt:
            self.logits = forward([self.state], [t], draft=True)[0]

    def propose(self, gamma):
        snap = self.state.snapshot()
        logits, out = self.logits, []
        for _ in range(gamma):
            tok = argmax(logits)
            out.append(tok)
            logits = forward([self.state], [tok], draft=True)[0]
        self._snap, self._logits = snap, self.logits
        return out

    def commit(self, emitted):
        self.state = State.restore(self._snap)
        logits = self._logits
        for t in emitted:
            logits = forward([self.state], [t], draft=True)[0]
        self.logits = logits


def speculative(prompt, n, draft_kind="ngram", gamma=4):
    """Greedy speculative decoding, parallel verify + rollback.

    Emitted ids are exactly target-only greedy by construction;
    check_c9 asserts it. Returns (ids, stats).
    """
    st = State()
    logits = prefill(st, prompt)
    context = list(prompt)
    small = SmallDraft(prompt) if draft_kind == "small" else None
    controlled = None
    if draft_kind.startswith("controlled:"):
        _, alpha, seed = draft_kind.split(":")
        controlled = (float(alpha), random.Random(int(seed)))
    out, proposed, accepted, steps = [], 0, 0, 0
    while len(out) < n:
        steps += 1
        if small is not None:
            draft = small.propose(gamma)
        elif controlled is not None:
            # Measurement harness only: draft agrees with target
            # argmax with prob. alpha per token (seeded), else a
            # random token. Sizes tokens/step + net speedup as a
            # function of the real acceptance the pod leg measures.
            alpha, rng = controlled
            clone = State.restore(st.snapshot())
            lg, draft = logits, []
            for _ in range(gamma):
                tok = argmax(lg)
                draft.append(tok if rng.random() < alpha
                             else rng.randrange(VOCAB))
                lg = forward([clone], [tok])[0]
        else:
            draft = ngram_draft(context, gamma)
        if not draft:
            tok = argmax(logits)
            out.append(tok); context.append(tok)
            if small is not None:
                small.logits = forward([small.state], [tok],
                                       draft=True)[0]
            if tok == EOS or len(out) >= n:
                break
            logits = forward([st], [tok])[0]
            continue
        proposed += len(draft)
        snap = st.snapshot()
        # Parallel verify: teacher-force all draft tokens, collecting
        # target argmax at each position (position 0 = current logits).
        preds = [argmax(logits)]
        for t in draft:
            preds.append(argmax(forward([st], [t])[0]))
        acc = 0
        while acc < len(draft) and draft[acc] == preds[acc]:
            acc += 1
        accepted += acc
        emitted = draft[:acc] + [preds[acc]]
        # Rollback, then replay exactly the emitted tokens.
        st = State.restore(snap)
        for t in emitted:
            logits = forward([st], [t])[0]
        if small is not None:
            small.commit(emitted)
        for t in emitted:
            if len(out) < n:
                out.append(t); context.append(t)
            if t == EOS:
                break
        if out and out[-1] == EOS:
            break
    stats = {"proposed": proposed, "accepted": accepted,
             "steps": steps,
             "acceptance": accepted / proposed if proposed else 0.0,
             "tokens_per_step": len(out) / steps if steps else 0.0}
    return out[:n], stats


def expert_bytes():
    """Synthetic expert weight bytes (f32) for the byte model."""
    return 2 * D * D * 4


def batch_byte_model(batch, topk=TOPK, n_expert=N_EXPERT,
                     exp_bytes=None, dense_bytes=0):
    """Bytes/step serial vs grouped under uniform routing.

    Expert dedup only amortizes when draws approach n_expert;
    dense/shared weights amortize linearly with batch. Real MoE
    routing is skewed (helps dedup); labelled assumption.
    """
    eb = expert_bytes() if exp_bytes is None else exp_bytes
    draws = batch * topk
    uniq = n_expert * (1.0 - (1.0 - 1.0 / n_expert) ** draws)
    serial = batch * dense_bytes + draws * eb
    grouped = dense_bytes + uniq * eb
    return {"batch": batch, "serial_bytes": serial,
            "grouped_bytes": grouped, "unique_experts": uniq,
            "amortization": serial / grouped if grouped else 0.0}


def spec_speedup_model(tokens_per_step, gamma, draft_ratio,
                       verify_per_pos=0.1):
    """Net speedup vs 1 token/step, gross of draft cost (plan gate).

    Verify of gamma+1 positions is grouped: cost 1 + verify_per_pos
    * gamma target-steps (assumption for pod leg to measure).
    """
    cost = 1.0 + verify_per_pos * gamma + gamma * draft_ratio
    return tokens_per_step / cost


def expected_tokens_per_step(alpha, gamma):
    """Iid per-token acceptance alpha: E[accepted+bonus]."""
    if alpha >= 1.0:
        return gamma + 1.0
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


class Server:
    """Minimal serving surface: greedy, bounded, named rejects."""

    def __init__(self, max_ctx=4096, max_batch=8, max_tokens=512,
                 queue_cap=16, cache_budget=1 << 20):
        self.max_ctx, self.max_batch = max_ctx, max_batch
        self.max_tokens, self.queue_cap = max_tokens, queue_cap
        self.cache = PrefixCache(cache_budget)
        self.queued = 0

    def _validate(self, req):
        if req.get("model") != MODEL_ID:
            raise Reject("unknown_model")
        if req.get("temperature", 0) != 0:
            raise Reject("sampling_unsupported_greedy_only")
        if req.get("stream"):
            raise Reject("streaming_unsupported")
        prompt = req.get("prompt_ids")
        if not isinstance(prompt, list) or not prompt or \
                any(not isinstance(t, int) or t < 0 or t >= VOCAB
                    for t in prompt):
            raise Reject("invalid_prompt_ids")
        n = req.get("max_tokens", 16)
        if not isinstance(n, int) or n < 1 or n > self.max_tokens:
            raise Reject("max_tokens_out_of_bounds")
        if len(prompt) + n > self.max_ctx:
            raise Reject("ctx_overflow")
        return prompt, n

    def submit(self, req):
        prompt, n = self._validate(req)
        if self.queued >= self.queue_cap:
            raise Reject("queue_full_backpressure")
        self.queued += 1
        try:
            hit, st = self.cache.longest_prefix(prompt)
            if st is None:
                st, hit = State(), 0
            if hit < len(prompt):
                logits = prefill(st, prompt[hit:])
            else:
                # Cached state consumed the whole prompt; next-token
                # logits are recomputed from prefix-minus-last-token
                # (bitwise; a real server would cache logits too).
                logits = self._logits_after(prompt)
            self.cache.put(prompt, st)
            ids = greedy(prompt, n, state=st, logits=logits)
            return {"model": MODEL_ID, "ids": ids,
                    "finish_reason": "eos" if ids and ids[-1] == EOS
                    else "length",
                    "cache_hit_prefix_len": hit}
        finally:
            self.queued -= 1

    def _logits_after(self, prompt):
        _, st = self.cache.longest_prefix(prompt[:-1])
        if st is None:
            return prefill(State(), prompt)
        return forward([st], [prompt[-1]])[0]

    def submit_batch(self, reqs):
        if len(reqs) > self.max_batch:
            raise Reject("batch_too_large")
        if len(reqs) > self.queue_cap:
            raise Reject("queue_full_backpressure")
        return [self.submit(r) for r in reqs]


