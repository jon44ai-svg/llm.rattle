# sink-f16-s780 — first-4 sink tokens in f16: quality/cost spike

s780, branch jewel/night-s780-sink, base origin/main c5bf252.
Spike only: no shipped-engine change, no promotion, no download,
$0. s778 (q8_0 K+V default) runs in parallel and owns any real
quantized-KV storage/kernel; this row only prices the sink
exemption that design would add: keep KV of positions 0..3 in
f16, quantize the rest. Source claim (kanban note): KVSink
(arXiv:2508.04257) — sink tokens break under KV quantization if
not preserved.

Method (simulation, declared): anchor-asserted transform of
shipped engine-v20-residue adding `--kv q8sim|q8sink4|q8sink1|
q4sim|q4sink4|q4sink1` plus full-logits `--score` dump (s639
shape). Storage stays f32; on KV write each head's K and V
(d=128) are quantize-dequantized in place, ggml-style block-32
symmetric (q8: scale=maxabs/127; q4: scale=maxabs/7), except
sink positions in sink arms, which get an f16 round-trip
instead. This isolates the *numerics* of the exemption; it is
not a speed measurement of a q8 kernel (s778's gate) and the
sim arms read f32 bytes, so no tok/s claim is made here.
Reference arm: shipped `--kv f32`. Corpus: alice ids
(archive/quality-kl/ggml_ids.txt), teacher-forced, full-vocab
KL(f32||arm) at pos16..47 (s639-comparable) and pos256..287
(longer ctx, sink mass diluted), flips, score NLL. [VM
EPYC-9D25 t1] taskset -c 3, load-threads 1; KL load-independent.

Cost side is analytic (cost.py): KV bytes/token for Qwen3-0.6B
(28 layers x 8 kv-heads x d128 x K+V): f32 224 KiB, f16
112 KiB, q8_0 59.5 KiB (34 B/32 elems), q4_0 31.5 KiB
(18 B/32). Sink exemption = fixed 4-token delta, amortized
over ctx for both storage and per-decode-token KV read bytes.

## Hypotheses

Written before any s780 build/run (rule 12).

- H1 q8 magnitude [VM EPYC-9D25 t1]: KL(f32||q8sim) mean
  pos16..47 in 0.02-0.50 nats. Why: q8 block step ~maxabs/127
  is ~10x f16's relative step, and s639 measured f16 KL mean
  0.0631 on these positions; but per-token block scales adapt,
  so not the naive 100x (KL ~ perturbation^2) either.
- H2 sink rescue at q8 [VM EPYC-9D25 t1]: KL(q8sink4) /
  KL(q8sim) mean ratio pos16..47 in 0.50-0.95. Why: first
  tokens carry outsized attention mass (sink), so their K/V
  error is weighted far above 4/32 of positions; against that,
  per-token block-32 scales already adapt to sink magnitudes,
  capping the rescue.
- H3 q4 stress / collapse claim [VM EPYC-9D25 t1]:
  KL(q4sim) >= 3x KL(q8sim) mean pos16..47, flips >= 8/32,
  and sink rescue stronger than q8: KL(q4sink4)/KL(q4sim)
  <= 0.70. Why: "prevents collapse" must show where quant is
  actually destructive; if it does not show at q4, the claim
  is scheme-specific (per-channel/global scales), not ours.
- H4 ctx dilution [VM EPYC-9D25 t1]: sink rescue ratio at
  pos256..287 is closer to 1 than at pos16..47 for both q8
  and q4 (ratio256 >= ratio16). Why: 4 sink tokens are a
  shrinking share of attended positions as ctx grows, even
  though sink attention mass persists.
- H5 sink count [VM EPYC-9D25 t1]: q4sink1 captures >= 50%
  of q4sink4's KL reduction vs q4sim (pos16..47). Why: the
  sink is concentrated at pos0 in most heads/layers; tokens
  1..3 are insurance, not the main mass.
- H6 cost [analytic]: f16 sink-4 overhead vs all-q8 KV is
  <= 0.1% of KV bytes at ctx4096 and <= 3% at ctx128, for
  both storage and per-token decode KV read. Why: fixed
  4 x (112-59.5) KiB = 210 KiB against ctx x 59.5 KiB.
- H7 identity [VM EPYC-9D25 t1]: transform binary with
  `--kv f32` reproduces pp128/gen128 gen_sha 6f9867799d6f
  (sim/dump code inert when off; else harness suspect).

Gate: recommend s778's design carry the f16 sink-4 exemption
iff q8 ratio <= 0.90 or q4 ratio <= 0.80 (cost ~0 per H6, so
even a small quality win pays; implementation is a pos<4
branch on write + split read of 4 tokens). If both ratios
> 0.95, record kill for block-32 schemes: per-token scales
already protect the sink, revisit only if s778 adopts
per-channel/global scales. Between: report, Jon/s778 decides.
No default change from this spike either way.
