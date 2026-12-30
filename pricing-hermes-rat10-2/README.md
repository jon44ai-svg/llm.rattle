# hermes rat10 pricing addendum — s598 s610 (2026-12-31)

Second half of the pricing batch (first half
`pricing-hermes-rat10/README.md`: s567 s617 s619 s600 s611 s597).
Two more claimed rows close as priced verdicts with no engine
change. No bench/probe/build run for either of these; all numbers
are citations to committed evidence with their original
machine/thread labels. s581/s420/s708 results are tracked in their
own rows and evidence dirs; s420 (ctx4096 KV f16 decode bench) is a
measurement that does not change either disposition below — s610's
speed comparison is vs f16 (not f32), and s598 needs threads, not
a long-ctx f16 ratio.

No promotion; shipped `engine-v20-residue` and its defaults stay
untouched.

## s598 — decode attn partition → priced/threading form, close done

Row note: refill stub "Refill2 todo<=10; hypotheses before/checked,
exact+paired [VM t1]..." Plan 09: KEEP, "decode attn partition:
ctx-dependent, after s420 long-ctx numbers; short-ctx attn too
small". Plan lane 06 P6-08 (`docs/plan-2026-12-28/06-attention-kv-session.md`):
split KV positions across threads t2/t4 with per-partition partial
softmax merged in fixed order, or head-split (whole KV heads per
thread, GQA groups intact → bit-identical by construction, no
merge); H: head-split t4 >= 1.6x attention-component at ctx4096,
whole-decode >= 1.15x at ctx4096, ~1.0x at ctx128; kill:
whole-decode < 1.05x at ctx4096 t4 → park until ctx>=16k target;
dep: threading pool decision (s704), P6-02 ctx curve.

What is on record:
- s714 `perf-attn-pricing-s714/README.md` H2(b): "s598 partition is
  a threading form: **exactly 1.000x at t1**, belongs to s704 t2/t4
  decision, not an exact t1 candidate"; the same document's
  `pricing.json` records the decode attn share 10.53% [VM t1
  contended, s699 shares only] and that a 1.02 decode gate needs a
  >= 18.6% attention cut (`cut_needed.decode.gate_1.02` = 0.1862) at
  that stratum.
- s704 (the threading decision row) is still **blocked**: all three
  RunPod slots were inconclusive (A/A > 3%, numbers not quotable;
  total ~$0.185, no 4th slot), no clean unquota'd t2/t4 paired
  evidence exists, and the s696 audit says s704 needs Jon-approved
  unquota'd hardware (Ryzen confirm optional Jon-side). The shipped
  `engine-v20-residue` has no threading pool on the prefill/decode
  attention path (threaded2 was a pre-v20 candidate; s590/s591 t2
  confirms were inconclusive-quiet).
- s420 (ctx4096 f16 vs f32 decode, run 52857150213 on a GH Actions
  runner, PR #436) measures a KV dtype speed ratio, not an
  attention-share or t2 scaling; it neither supplies the thread
  pool nor changes the t1 = 1.000x fact.

Disposition: **done, priced/deferred as a threading form**. There
is no standalone t1 candidate (1.000x by construction: at t1 the
partition is a no-op copy of the serial loop), so the row cannot be
worked as an exact t1 speed candidate. Its content (head-split
whole heads across threads, GQA groups intact, bit-identical; or
position-split with ordered merge) belongs to the s704 threading
lane; re-open a fresh row only when (a) s704 lands a clean unquota'd
t2/t4 decision and (b) the thread pool exists on engine-v20-residue
attention, then with P6-08's gates verbatim (head-split t4
attention >= 1.6x, whole-decode >= 1.15x at ctx4096, kill < 1.05x
@4096 t4). No engine change.

## s610 — f16 K-head hybrid candidate → priced quality-insurance flag, close done

Row note (board): "KEEP W+2 f16 K-head hybrid: s499 tail hybrid
done, per-head form distinct; needs s420+s639 quality gate".
Plan 06 P6-03 (`docs/plan-2026-12-28/06-attention-kv-session.md`):
candidate flag `--kv f16head{32,64,128,256}`: first H positions' K
stored f32, all else f16, V all f16; replay-quality on s422 dumps +
engine ppl/QA; paired speed ctx1024/4096 vs f16 (expect neutral:
+7 MiB flat). H: KL_mean <= 0.6x all-f16 at H=128 (proxy said 0.47x
at ctx~1.1k), cos_min >= all-f16, decode paired 0.99-1.01x vs f16.
Gate: G-APPROX vs f16 (it is numerics-changing vs both pins; new
gen_sha pin recorded), speed >= 0.99x f16. Kill: KL_mean > 0.8x
f16 at H=256 or speed < 0.98x. **Jo: yes — shipping any new
approximate KV flag, and whether head-hybrid may ever be an auto
resolution, is Jon's call.**

What is on record:
- s499 `archive/bench-s499-kv-f16tail-hybrid/README.md` amendment
  results (real KV dumps, quality proxy only, no speed):
  f16-old+f32-head128 KL_mean ratio vs all-f16 was **0.471 prose /
  0.463 code** (passes the <= 0.6x line; head32 0.518/0.494,
  head256 0.449/0.434); cos_min >= all-f16; K-f32-head128+V-f16-all
  gives bit-identical KL to full f32-head128 (V cannot change KL,
  identical relL2 within 5%). Bytes at ctx4096: f32-head128 =
  **118,272 B/token vs f16 114,688 (+3.125%)**; head-vs-tail is a
  pure placement at equal cost. s499 H7: proxy cannot settle ppl/QA
  or greedy-id divergence, and says nothing about speed; integration
  stays gated on an engine flag with ppl/QA + gen_sha divergence
  point + quiet paired bench.
- s639 `quality-kl-f16-s639/` (KL f16 vs f32) is done: KL(f32||f16)
  simd mean 0.0631, median 0.0341, max 0.5712@pos30, top4 0.558,
  flips 5/32 [VM t1] — i.e. plain f16 already has a measurable
  quality cost the hybrid is meant to insure.
- Engine reality: shipped `engine-v20-residue` supports only
  `--kv f32|f16|auto`; there is no `f16head` flag or head/body split
  in `engine.rt` (grep f16head = 0 hits; the --kv parser accepts
  three values). Shipped default is f32, where this hybrid is
  **1.000x by construction** and unreachable via auto; at short ctx
  the s581 Actions K/V evidence shows f16 is already a KV-bytes
  trade, not a default.
- s420 (ctx4096 f16/f32 decode, in flight at write time) informs
  the f16 stratum speed question; it does not change the s610
  verdict: the hybrid's own pre-registered speed hypothesis is
  neutral vs f16 (0.99-1.01x, +3.1% bytes), it is a quality-insurance
  candidate for opt-in long-ctx f16, and it requires Jon's
  approximate-KV flag decision before any engine implementation.

Disposition: **done, priced as a quality-insurance flag candidate —
no engine change now**. The proxy half passes (KL_mean 0.47/0.46x
all-f16 at head128, cos_min >= all-f16, +3.125% bytes at ctx4096),
but there is no engine flag to bench against shipped residue (zero
at the shipped f32 stratum) and shipping any new approximate KV flag
is explicitly Jon-gated (P6-03 Jo: yes). Re-open a fresh row only
after Jon approves an approximate-KV flag implementation, with
P6-03's gates verbatim: engine ppl/QA G-APPROX vs `--kv f16`, new
gen_sha pin recorded, quiet paired ctx1024/4096 vs f16 >= 0.99x,
kill KL_mean > 0.8x at H=256 or speed < 0.98x. No engine change,
no download, no promotion.

## Limits

- All quoted speed/KL figures keep their source labels; the s499
  numbers are a replay proxy, not engine ppl/QA or speed.
- s598's 1.000x at t1 is structural (no threads = no partition);
  no t1 bench was run or needed.
- s610's 1.000x at shipped f32 is structural (flag absent; f32
  default path unchanged); no engine exists to bench yet.
- s420's in-flight run is cited only as context; its result lands
  in `s420-longctx-kvf16/` with its own numbers.

## Hypotheses checked (addendum)

Written before the board updates: both rows close without an engine
change because each is structurally zero at the shipped stratum
(s598 t1; s610 default f32) and their prerequisites are on record as
unmet/Jon-gated (s704 blocked; P6-03 Jo approval). Quoted gates and
kill lines are verbatim from plan 06 and the s499 README; no new
numbers are introduced.
