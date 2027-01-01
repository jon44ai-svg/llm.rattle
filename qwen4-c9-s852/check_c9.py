"""C9 (s852) synthetic gates. Run: python3 -I qwen4-c9-s852/check_c9.py"""
import os, random, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serving as sv

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print("PASS %s %s" % (name, detail))
    else:
        FAIL += 1
        print("FAIL %s %s" % (name, detail))


def bits(logits):
    return struct.pack("<%dd" % len(logits), *logits)


def reject_name(fn):
    try:
        fn()
    except sv.Reject as e:
        return str(e)
    return None


rng = random.Random(852)
prompt = [rng.randrange(1, sv.VOCAB) for _ in range(24)]

# H1 prefix cache: snapshot/restore + longest-prefix bitwise.
st = sv.State()
full_logits = sv.prefill(st, prompt)
snap = st.snapshot()
restored = sv.State.restore(snap)
check("snapshot_roundtrip_bytes", restored.snapshot() == snap)
cont_a = sv.greedy(prompt, 16, state=st, logits=full_logits)
st2 = sv.State.restore(snap)
cont_b = sv.greedy(prompt, 16, state=st2, logits=full_logits)
check("restore_continuation_ids", cont_a == cont_b, str(cont_a[:4]))

cache = sv.PrefixCache(budget_bytes=1 << 20)
prefix = prompt[:16]
pst = sv.State(); sv.prefill(pst, prefix)
cache.put(prefix, pst)
hit, hst = cache.longest_prefix(prompt)
hit_logits = sv.prefill(hst, prompt[hit:])
check("prefix_hit_len", hit == 16, "hit=%d" % hit)
check("prefix_hit_logits_bitwise", bits(hit_logits) == bits(full_logits))
check("prefix_hit_ids", sv.greedy(prompt, 16, state=hst,
                                  logits=hit_logits) == cont_a)
hit0, none_st = cache.longest_prefix([1, 2, 3])
check("prefix_miss", hit0 == 0 and none_st is None)

small_cache = sv.PrefixCache(budget_bytes=len(snap) * 2)
for i in range(6):
    p = [10 + i] * 8
    s = sv.State(); sv.prefill(s, p)
    small_cache.put(p, s)
check("lru_eviction_bounded", small_cache.bytes <= len(snap) * 2
      and small_cache.evictions >= 1,
      "bytes=%d evictions=%d" % (small_cache.bytes,
                                 small_cache.evictions))
check("reject_snapshot_too_large",
      reject_name(lambda: sv.PrefixCache(16).put(prefix, pst))
      == "snapshot_exceeds_cache_budget")
bad = bytearray(snap); bad[-1] ^= 1
check("reject_corrupt_snapshot",
      reject_name(lambda: sv.State.restore(bytes(bad)))
      == "corrupt_snapshot")
check("reject_cache_model_mismatch",
      reject_name(lambda: sv.State.restore(snap, "other-model"))
      == "cache_model_mismatch")

# H2 batching: grouped == serial bitwise, score + gen, mate-invariant.
prompts = [[rng.randrange(1, sv.VOCAB) for _ in range(12)]
           for _ in range(8)]
for batch in (1, 2, 4, 8):
    # score (prefill) position-by-position batched vs serial
    states = [sv.State() for _ in range(batch)]
    logits_b = None
    for pos in range(12):
        logits_b = sv.forward(states,
                              [prompts[i][pos] for i in range(batch)],
                              grouped=True)
    ok = True
    for i in range(batch):
        s = sv.State()
        lg = sv.prefill(s, prompts[i])
        ok &= bits(lg) == bits(logits_b[i])
    check("batch_score_bitwise_b%d" % batch, ok)
    # gen: grouped decode ids == single-stream greedy per sequence
    states = [sv.State() for _ in range(batch)]
    for pos in range(12):
        logits_b = sv.forward(states,
                              [prompts[i][pos] for i in range(batch)],
                              grouped=True)
    gen = [[] for _ in range(batch)]
    for _ in range(16):
        toks = [sv.argmax(lg) for lg in logits_b]
        for i, t in enumerate(toks):
            gen[i].append(t)
        logits_b = sv.forward(states, toks, grouped=True)
    ok = all(gen[i] == sv.greedy(prompts[i], 16)
             for i in range(batch))
    check("batch_gen_ids_b%d" % batch, ok)
# mate invariance: seq0 alone vs with different mates
solo = sv.greedy(prompts[0], 16)
states = [sv.State() for _ in range(4)]
mates = [prompts[0], [5] * 12, [9] * 12, [200] * 12]
for pos in range(12):
    lg = sv.forward(states, [m[pos] for m in mates], grouped=True)
gen0 = []
for _ in range(16):
    toks = [sv.argmax(x) for x in lg]
    gen0.append(toks[0])
    lg = sv.forward(states, toks, grouped=True)
check("batch_mate_invariance", gen0 == solo)

bm = {b: sv.batch_byte_model(b) for b in (1, 2, 4, 8)}
check("byte_model_synth_monotonic",
      bm[8]["amortization"] > bm[4]["amortization"]
      > bm[2]["amortization"] > 1.0,
      " ".join("b%d=%.3f" % (b, bm[b]["amortization"])
               for b in (1, 2, 4, 8)))
real = {b: sv.batch_byte_model(b, topk=8, n_expert=256,
                               exp_bytes=1, dense_bytes=8)
        for b in (4, 8)}
check("byte_model_real_width_shape",
      1.5 < real[4]["amortization"] < real[8]["amortization"] < 2.2,
      "b4=%.3f b8=%.3f (dense=8 expert-units assumed)"
      % (real[4]["amortization"], real[8]["amortization"]))
expert_only = sv.batch_byte_model(8, topk=8, n_expert=256,
                                  exp_bytes=1, dense_bytes=0)
check("byte_model_expert_dedup_weak_real",
      expert_only["amortization"] < 1.2,
      "b8 expert-only=%.3f unique=%.1f/64 draws"
      % (expert_only["amortization"], expert_only["unique_experts"]))

# H3/H4 speculative: exact verify for every draft/gamma/corpus.
corpora = {
    "random_prompt": prompt,
    "repetitive_prompt": (prompt[:6] * 8),
    "short_prompt": prompt[:4],
}
for cname, cp in corpora.items():
    want = sv.greedy(cp, 48)
    for kind in ("ngram", "small", "controlled:0.6:3",
                 "controlled:1.0:3"):
        for gamma in (2, 4, 8):
            ids, stats = sv.speculative(cp, 48, kind, gamma)
            check("spec_exact_%s_%s_g%d" % (cname, kind, gamma),
                  ids == want,
                  "acc=%.3f tok/step=%.2f"
                  % (stats["acceptance"], stats["tokens_per_step"]))
# controlled-alpha: tokens/step tracks iid formula; kill-line shape.
for alpha in (0.2, 0.4, 0.6, 0.8):
    ids, stats = sv.speculative(prompt, 192,
                                "controlled:%s:11" % alpha, 4)
    exp = sv.expected_tokens_per_step(alpha, 4)
    check("spec_alpha_%.1f_tokens_per_step" % alpha,
          abs(stats["tokens_per_step"] - exp) < 0.35,
          "measured=%.3f expected=%.3f raw_acc=%.3f net@draft0.15=%.3f"
          % (stats["tokens_per_step"], exp, stats["acceptance"],
             sv.spec_speedup_model(stats["tokens_per_step"], 4, 0.15)))
net40 = sv.spec_speedup_model(sv.expected_tokens_per_step(0.4, 4),
                              4, 0.15)
net60 = sv.spec_speedup_model(sv.expected_tokens_per_step(0.6, 4),
                              4, 0.15)
check("spec_kill_line_shape", net40 < 1.0 < net60,
      "net(alpha=.4)=%.3f net(alpha=.6)=%.3f gamma=4 draft_ratio=.15"
      % (net40, net60))

# H5 serving surface: named rejects + determinism + cache invariance.
srv = sv.Server()
req = {"model": sv.MODEL_ID, "prompt_ids": prompt, "max_tokens": 16}
r1 = srv.submit(req)
r2 = srv.submit(req)  # prefix-cache hit path
fresh = sv.Server().submit(req)
check("serve_determinism_cache_hit", r1["ids"] == r2["ids"]
      == fresh["ids"] and r2["cache_hit_prefix_len"] == len(prompt),
      "hit=%d" % r2["cache_hit_prefix_len"])
check("serve_ids_match_greedy", r1["ids"] == sv.greedy(prompt, 16))
for name, bad_req in [
        ("unknown_model", dict(req, model="nope")),
        ("sampling_unsupported_greedy_only", dict(req, temperature=0.7)),
        ("streaming_unsupported", dict(req, stream=True)),
        ("invalid_prompt_ids", dict(req, prompt_ids=[])),
        ("invalid_prompt_ids", dict(req, prompt_ids=[99999])),
        ("max_tokens_out_of_bounds", dict(req, max_tokens=0)),
        ("max_tokens_out_of_bounds", dict(req, max_tokens=99999)),
        ("ctx_overflow", dict(req, prompt_ids=[1] * 4090,
                              max_tokens=16))]:
    check("reject_" + name,
          reject_name(lambda b=bad_req: srv.submit(b)) == name)
check("reject_batch_too_large",
      reject_name(lambda: srv.submit_batch([req] * 9))
      == "batch_too_large")
check("reject_queue_full_backpressure",
      reject_name(lambda: sv.Server(queue_cap=2)
                  .submit_batch([req] * 3))
      == "queue_full_backpressure")
batch_resp = srv.submit_batch([req, dict(req, prompt_ids=prompt[:8])])
check("serve_batch_ok", batch_resp[0]["ids"] == r1["ids"])

print("check_c9: %d/%d PASS" % (PASS, PASS + FAIL))
sys.exit(1 if FAIL else 0)
