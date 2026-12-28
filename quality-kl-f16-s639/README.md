# quality-kl-f16-s639 — s639 KL f16 vs f32 [VM t1]

Wave2-F, branch quill/session-load, base origin/main a06513e.
Candidate only, disjoint dir; shipped decode2 untouched, no
promotion/downloads/notebooks. Harness = s630 shape (full-logits
--score dump, anchor-asserted transform from shipped decode2),
ours-only: what does f16 KV cost vs f32 KV, in exact full-vocab
KL, on the s430/s630 alice positions widened to all 32 pos
16..47? Shipped relevance: --kv auto resolves f16 at cap>=4096,
so this prices the long-context default. s630 findings reused:
KL(ggml-default||ours f32 simd) 0.1052 and (||ours f16 simd)
0.0512 on 8 pos, gap30 f16 overshoot -0.48 nat; attn exact/w
-46% KL vs simd (QK dot order). Arms: kv f32/f16 x attn
simd (shipped default) / exact. KL both directions, flips,
f32-top logprob gap under f16, max |lp diff|, score NLL mean,
s630 8-pos subset reported for comparability (DEAD-ENDS #30:
mean + top4-share + flips, never trimmed).

## Hypotheses

Written before any s639 build/run (rule 12). [VM t1] taskset
-c 3 --load-threads 1; KL is load-independent, loadavg recorded.

- H1 magnitude [VM t1]: KL(f32||f16) attn simd, mean over
  32 pos, 0.01-0.10 nats; median < mean (outlier-driven,
  top4-share >= 0.4). Why: f16 KV rounding is ~2^-11 relative
  per element but compounds over 28 layers; s630 f16 arm moved
  KL vs ggml by 0.054 and top-token lp by ~0.5 nat at pos30,
  so the f32->f16 perturbation itself is that order, not
  1e-4 and not 1 nat.
- H2 worst position [VM t1]: max per-pos KL(f32||f16) simd
  >= 0.05, argmax in {18,26,30,32} (s514 outlier set). Why:
  same positions where small numerics changes amplify.
- H3 flips [VM t1]: top1 flips f32 vs f16 simd <= 4/32.
  Why: greedy gen_sha differs f16 vs f32 by design over 128
  tokens, but per-position top1 on teacher-forced alice
  should mostly agree.
- H4 attn interaction [VM t1]: KL(f32||f16) exact within
  0.5-2.0x of simd mean. Why: s630 attn exact moved KL vs
  ggml -46% via QK dot order; f16 rounding is orthogonal
  noise, should not vanish or explode under exact order.
  Outside the band = interaction worth naming.
- H5 NLL [VM t1]: |mean score NLL f16 - f32| (pos16..47,
  simd) <= 0.02 nats. Why: KL mean H1 with target-token lp
  gaps averaging near zero.
- H6 pin [VM t1]: dump binary pp128/gen128 f32 gen_sha ==
  6f9867799d6f (dump is score-only; else harness suspect).

Gate/verdict shape: mean KL < 0.01 and flips 0 => f16-auto
quality cost negligible, say so. Mean >= 0.03 or flips >= 3
=> cost is real; recommendation = name it wherever --kv auto
is documented/promoted, Jon decides any default change.
Between = report numbers, no default claim either way.

## Hypotheses checked (`harness.log`, `results.json`) [VM t1]

Loadavg 4.20 -> 5.38 (KL load-independent). Build unproved -O3
866,072 B, one known simplify note. Raw ours_*.log (49 MB/arm)
not committed; harness.py regenerates.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | KL(f32\|\|f16) simd mean 0.01-0.10, top4>=0.4 | mean **0.0631**, median 0.0341, top4 0.558; reverse 0.0638 | **held** |
| H2 | max >=0.05 at outlier pos | max **0.5712 @pos30** | **held** |
| H3 | flips <=4/32 | **5/32** simd (3/32 exact) | **failed** |
| H4 | exact/simd KL ratio 0.5-2.0 | 0.0484/0.0631 = 0.77 | **held**: exact order shrinks f16 cost ~23%, no explosion |
| H5 | \|dNLL\| <=0.02 | f16 NLL 3.8185 vs f32 3.8495, diff **-0.0309** (f16 lower) | **failed as stated**: f16 is not worse on alice NLL; it is a different distribution (H1), direction on one 32-pos corpus is noise |
| H6 | gen_sha pin | `6f9867799d6f` exact | **held** |

s630 8-pos subset: KL(f32||f16) simd 0.1491, exact 0.0764 —
the outlier-heavy subset overstates the 32-pos mean 2.4x;
quote 32-pos. Max |lp diff| 5.886 simd / 3.316 exact (tail
tokens; top-token gaps in results.json).

Verdict per gate: mean 0.0631 >= 0.03 and flips 5 >= 3, so the
f16-KV quality cost is **real, not negligible** — same order as
the whole s430 KL vs ggml (0.0498). Recommendation: name this
wherever `--kv auto` (f16 at cap>=4096) is documented or
promoted; any default change (auto threshold, attn exact
pairing — exact cuts f16 KL to 0.0484 and flips to 3) is Jon's
decision. Not a correctness bug: f16 NLL on alice is lower.
