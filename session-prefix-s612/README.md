# session-prefix-s612 — s612 prefix session integrate [VM t1]

Wave2-F, branch quill/session-load, base origin/main a06513e.
Candidate only, disjoint dir; shipped engine-v19-kvauto-decode2
untouched, no promotion (Jon's call), no downloads/notebooks.

Delta vs s424/s501: those proved multi-turn prefix reuse on
engine-v19-kvauto (f32+f16, exact-prefix, stop-aware accounting,
T3 prefill 5.18x paired contended). s612 *integrates* the same
--session-ids/--session-gens transform onto the currently
shipped decode2 engine (anchor-asserted transform.py) and adds
the integration gates s501 left open: single-turn shipped
gen_sha pins unchanged (f32 6f9867799d6f / f16 4a9dee8c4031,
pp128/gen128), orig-drop session identity (arena drops after
turn 1; turn 2+ prefill on repack path), and a divergence probe
(token 100 changed -> reuse=100). Cap-growth realloc, cached
logits, ChatML assembly stay out (named, as in s501).

## Hypotheses

Written before any s612 build/run (CLAUDE rule 12). Qwen3-0.6B
Q4_K_M, greedy, repack unless stated, taskset -c 3
--load-threads 1 [VM t1], loadavg per run, paired alternating
rounds for the ratio; absolutes quoted only with loadavg.
Shapes = s501: T1 pp128 gen8 (fed 135), T2 = pp128+gen1+
pp128[64:72] (144), T3 = T2+gen2+pp128[80:88]; prompts built
from probe gen ids per kv mode; stop-aware accounting
(fed = prompt_len + len(gen) - 1, suffix 9).

- H1 f32 3-turn identity [VM t1]: T1 == s424 pin
  198,32313,11,279,1196,374,10161,911; T2/T3 gen == full-
  prefill controls, all 3 paired rounds. Why: decode2 is
  kernel-only vs kvauto (gen_sha identical by promotion gate),
  reused KV bytes are exact; risk is suffix-chunk lane count
  changing accumulation (held at suffix 9/17 in s501/s424).
- H2 accounting [VM t1]: switches fed/lcp/reuse_next =
  135/135/135 then fed2/fed2/fed2 (fed2 = 144+len(gen2)-1);
  reuse/suffix 0/128, 135/9, fed2/9 every round.
- H3 prefill skip [VM t1]: paired median control-T3
  prefill_ms / session-T3 prefill_ms >= 3 (gate >= 2),
  expected 3-7x (s501 median 5.18x contended; loadavg at
  writing ~1.6, quieter, so ratio should not collapse).
- H4 f16 identity [VM t1]: 3-turn --kv f16 T2/T3 == f16
  full-prefill controls, accounting = H2.
- H5 exact-prefix [VM t1]: T2 == fed tokens (135 ids) gen4:
  lcp=135, reuse capped 134, suffix=1, gen4 == control.
- H6 guards: --score+session, gens count mismatch, gens
  zero, malformed ids all reject rc != 0.
- H7 shipped pins [VM t1]: candidate single-turn pp128/gen128
  gen_sha == 6f9867799d6f (f32) and 4a9dee8c4031 (f16).
  Why: session code is inert without --session-ids; any pin
  move means the transform touched the shipped path and the
  candidate is not integration-ready.
- H8 orig-drop session [VM t1]: --prefill orig-drop T1+T2:
  T1 == pin, T2 gen == orig-drop full-prefill T2 control,
  switch 135/135/135. Risk: arena drop after turn 1 leaves
  turn-2 suffix prefill on repack kernels reading reused KV
  written by orig-layout kernels; identity requires orig vs
  repack KV writes bit-equal (gen_sha equality across modes,
  s531, suggests yes at gen level, not yet at KV-byte level
  across a reuse boundary).
- H9 divergence [VM t1]: T2 prompt = pp128 with token 100
  replaced, truncated to 116 ids, gen8: switch fed=135
  lcp=100 reuse_next=100, gen == full-prefill control.
  Causal attention: stale KV past 100 never read.

Gate: integration-ready evidence iff H1,H2,H4,H5,H6,H7,H8,H9
hold and H3 median >= 2. Promotion still Jon's call.

## Hypotheses checked (`gates.txt`, check.py exit 0, 30 PASS) [VM t1]

Build: unproved -O3, 870,392 B, exactly the one known simplify
note; transform base `09b60057bb0a` -> candidate `983de4ecae41`,
8262 lines. Loadavg 1m 1.01-7.75 across runs (sibling-contended;
prefill ~10-15 tok/s vs ~60 quiet — paired ratios only).
Note: /tmp tmpfs was full (sibling builds); build OUT moved to
~/workspace/.llm-rattle-build/s612 (build.sh default updated).

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | f32 T1 pin, T2/T3 == controls, 3 rounds | identical every round; T2 `323,87457,30,151645` EOS len4, T3 gen8 as s501 | **held** |
| H2 | switches 135 then 147, suffix 9 | exactly 135/135/135, 147/147/147 every round | **held** |
| H3 | paired median T3 ratio >=3 (gate>=2), 3-7x | ratios 6.46/4.60/4.69, median **4.69x** | **held** (s501 5.18x, s424 4.97x — same band on decode2) |
| H4 | f16 identity + accounting | identical T1/T2/T3 (f16 ids == f32 ids here), switches exact; single-pair ratio 4.25x | **held** |
| H5 | exact-prefix reuse 134 suffix 1 gen==ctrl | exactly that | **held** |
| H6 | 4 guards reject | all rc=1 | **held** |
| H7 | single-turn pins f32/f16 pp128/gen128 | `6f9867799d6f` / `4a9dee8c4031` exact | **held**: session transform inert without the flag; shipped path untouched |
| H8 | orig-drop session identity | T1 pin, T2 == orig control, switch 135 exact | **held**: orig-written KV reused by repack suffix prefill bit-exact at gen level |
| H9 | divergence reuse=100 identity | fed135 lcp100 reuse100, gen `30,151645` == control | **held** |

What it changes: s612 gate met — prefix-session is integrated
onto shipped decode2 in candidate form with shipped pins,
orig-drop and divergence identity, 4.69x paired T3 prefill skip
[VM t1] contended. Promotion into shipped engine dir / real
session API (cap growth, cached logits, ChatML assembly) is
Jon's call, not done here.
