# s648 fair-suite design (hypotheses + protocol only)

Prep under s671; NOT run here: bench slot not quiet
(loadavg1m 2.30-4.08 at design time, parallel W-next
workers; quiet-bench cap 1). Run only in a quiet slot
(loadavg1m < 2 sustained, ideally <=1.5) or [GH Actions
t1] with CPU-model stratum recorded. Absorbs s640
(pp256), s641 (pp1024), s642 (decode ctx512), s647
(longgen) per handoff claim order; those rows close
only when this suite runs, not on this design doc.

## Hypotheses

Metric: paired interleaved ratio vnni-auto / ggml,
same session, same machine+threads, median of >=7
rounds, AB/BA order alternating. [VM t1] unless noted.

- F1 pp128 ratio 0.60-0.95. Why: [GH Actions t1] Xeon
  0.6686 / EPYC 0.8584 strata swing; VM is EPYC-class
  but quota/steal differs — range spans strata, point
  prediction refused.
- F2 pp512 and pp1024 ratios each within +-0.10 of
  pp128 ratio, direction: pp1024 <= pp128 (attention
  share grows, chunk128 re-streams weights 8x vs ggml
  large ubatch). Falsifiable padding/chunk signature.
- F3 decode gen128 at ctx128 ratio 0.85-1.10; decode
  at ctx512 (depth-matched: ggml tg at same ctx, not
  tg128-from-empty) ratio <= ctx128 ratio by 0-0.08
  (KV read share grows; f32 KV auto threshold 4096).
- F4 longgen (gen512) decode ratio within +-0.03 of
  gen128 ratio (no drift/leak); A/A arm (vnni vs vnni,
  ggml vs ggml) median 0.98-1.02, range width <8% —
  if A/A fails, session is noise, ratios unquotable.
- F5 identity: gen_sha `6f9867799d6f` (f32 auto),
  Paris QA, dispatch choice printed (decode=vnni
  expected [VM t1]); ggml build pinned
  llama-b13368 `~/workspace/llm-test-vm/llama-b13368/`.

## Protocol

- Stratified, never pooled: report per machine class
  ([VM t1], [GH Actions t1 Xeon], [GH Actions t1 EPYC]
  as sampled), CPU model + flags + loadavg per session,
  dispatch choice + RSS per run. North-star wording
  follows worst labelled stratum, claim threshold
  >=1.05 both axes, 3 runs named class (lane 10).
- Arms per session: vnni auto, ggml, A/A controls
  (vnni-auto repeat + ggml repeat) interleaved in the
  same round-robin so steal hits all arms; >=7 rounds,
  median + range, per-round ratios (not ratio of
  medians). Serialize: one heavy process at a time,
  taskset t1, load gate checked before each round;
  abort/flag session if loadavg1m >=2 mid-session.
- Shapes: pp128/256/512/1024 (same ids family,
  prefix-extended), decode gen128 from pp128, decode
  gen128 depth-matched at ctx512 (prefill 512 first,
  both engines), longgen gen512 from pp128. ggml:
  llama-bench -p/-n with -d depth for ctx512 arm,
  threads=1, same GGUF file, mmap settings recorded.
- Chunk recorded (default 128); no chunk sweep in
  fair suite (s562/P1-15 separate paired experiment).
- Outputs capped: raw logs to files in the s648
  evidence dir, summary table only in README/STATUS;
  gen_sha + ids checked per vnni run, any mismatch
  voids the session.
- Kill/continue: pp ratio <0.80 quiet => prefill diet
  + chunk rows outrank decode kernel rows; decode
  ratio <0.90 => dispatch/multi-acc first; both
  >=1.05 in a stratum => promotion packet input only
  (promotion is Jon's call, KL parity also required).
