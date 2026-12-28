# Release notes — engine-v19 final candidate (s213, updated s245/s264, quiet s272/s286, 2026-12-27)

**Status: shipped (2026-12-28, s428).** Jon chose option B+:
**`engine-v19-kvauto/`** is the shipped engine (Qwen3-0.6B
Q4_K_M), accepting opt-in `--kv auto` T=4096, default `--kv f32`.
History below is the candidate record; the promotion-shaped
candidate at s255 was **`archive/engine-v19-full-combine-strict/`**:
v19-topk + parload2 + P0 guards + runtime `--kv f32|f16`
(default f32) + `--score` + GGUF strict checks. Promotion is Jon's call — decision packet in
`docs/ADOPTION-2026-12-27.md` (s194/s221; four decisions),
recommendation there (s284 quiet-complete ask): promote
combine-strict on the completed quiet evidence, hold for
more quiet rounds, or minimal-stack instead; `--kv auto` threshold is Jon's call.
All bench numbers below are [VM t1] paired same-round ratios
under sibling contention unless labelled; absolutes are not
quotable and nothing compares across machines.

This update supersedes the s213 framing (candidate =
`archive/engine-v19-topk/` alone). Two s213 claims are now stale and
corrected here: runtime KV flag-gating **is** feasible
(s228/s234, dual storage + call-site dispatch), and the
quiet run has a second honest no-run attempt (s227).

## What's in

Seven stacked stages on v17, each anchor-asserted; the kvflag
stage takes the committed `archive/engine-v19-full/engine.rt`
sha256-pinned (`b47d25ec…`) as input:

| stage | task | change |
|---|---|---|
| engine-v18-i16fix | s181 | exact split-16 i16 reduce; fixes a reachable wrap in v17 (32·15·127 = 60960 → −4576 through the real quantizer) |
| engine-v18-fusedrope | s146 | fused QK-norm + RoPE + KV append (`qk_norm_rope_kv`) |
| engine-v18-argmax | s153 | fused greedy argmax on the Q6 repack path; sampling/`--debug` keep full logits |
| engine-v18-simdquant | s183 | SIMD `quantize_block`, bit-identical (micro memcmp); only 1.11× — Rattle has no vector f32→i32 cast, see `docs/UPSTREAM-ASKS.md` |
| engine-v18-topk | s182 | threshold-select top-k sampler for `temp>0, 0<k≤256`, replacing a full sort of ~151.6k candidates/step |
| engine-v18-parload | s202 | parallel `repack_stream`, `--load-threads` (auto = min(parallelism, 4)) |
| guards (`apply_guards`) | s208/s217 | P0 #1–#5 extreme guards: quantizer hypothesis H, softmax denom, RMSNorm ss, stale-acts poison, NaN temp — fail loudly instead of silent corruption |
| `--kv f32\|f16` | s228/s234 | runtime KV storage flag, default f32; only the selected cache pair allocated (229,376 vs 114,688 B/token, banner-printed); fixed per run, bad value rejected |

`engine.rt` 7,766 lines, sha256 `1cc90e00…`; binary 862,656 B
(v19-full 808,376 B, +6.7% for carrying both attention paths;
v17 ref 747,656 B as built in s222). Still an unproved build
(`--unproved -O3`, pinned compiler); promotion changes the
default, not the proof status. No proof weakened anywhere.
`tools/check_transforms.py` 20/20 including this dir (s211).

Variants, not this candidate:

- `archive/engine-v19-topk/` (s189) — the s213 candidate; minimal
  bit-identical stack, fallback if guards/parload/kvflag
  pricing in the quiet run disappoints.
- `archive/engine-v19-full/` (s222) — same minus `--kv`; bit-identical
  in all modes, zero `simplify` notes.
- `archive/engine-v19-kvf16/` (s192) — f16-only KV. Superseded as a
  shipping shape by `--kv f16`; keep as record.
- `archive/engine-v19/` (s184) — stack minus topk. Redundant; record.
- `archive/engine-v18-parload2/` (s229) — disjoint-slice parload
  removing s202's fragment-concat copy (t1 penalty gone by
  construction; paired load t1 0.888, t2 0.450, t4 0.376
  [VM contended]). **Not yet re-stacked** into the full
  candidate — re-stack at adoption, or accept s202's t1
  ~1.15× concat cost in-stack (s218).

Not stacked, deliberately: fusedgateup (no measurable gain),
fusedswiglu (do-not-ship, kills autovectorisation), ppl
(`--score` is a tool, s83; v19 stack verified against it in
s224), per-row Q8 KV (fails real-KV quality gate, s203 —
do not integrate; kchan128 is bytes-only, s216).

## Headline results

- **Temp/top-k decode ~1.7×**: v19-topk paired **1.667×**
  temp0.7/k40 pp128/gen64 [VM t1 contended]. Sampler alone
  (s193): paired decode **1.72–2.76×** across k5–k256,
  controls (greedy/k0/k300) 0.98–1.01.
- **Parallel load**: paired warm load **0.60–0.69×** in-stack
  at t2/t4 (s218); t1 ~1.15× concat penalty until parload2
  (s229) is re-stacked. Cold load unproven.
- **KV-f16 behind flag**: half KV bytes exact; quality gate
  FLAG with no measurable degradation — ppl 21.9530 vs
  23.2243 Gettysburg (s188, not an improvement claim),
  2,605-token corpus aggregate 29.9003 vs 30.3212, Δ −0.0140
  NLL (s204); real-KV cos_min 0.99999 (s203). Default stays
  f32; `--kv auto` threshold is Jon's policy call, not
  implemented.
- **Guards**: behaviour change only on extreme inputs
  (silent NaN/zero-norm → loud `error: guard: …`); cost
  unmeasured — the finite-check loop in SIMD `quantize_block`
  is the one place guards may cost more than on v17 (s217).
- **Greedy speed: unresolved.** Paired dec 0.932
  [0.831–1.011] for v19-topk straddles 1.0; stage ceilings
  each ≲1.6% are below the contended noise floor. No greedy
  speedup is claimed.
- **Correctness fix**: the i16 wrap is reachable in shipped
  v17 and exact-fixed here at ~0 cost.

## Gates passed [VM t1]

- Default mode bit-identical: pp128/gen128
  `gen_sha 6f9867799d6f`, banner `kv=f32 …229376`; explicit
  `--kv f32` ids == default; seeded (0.7/k20/s42) default ==
  explicit f32; Paris ids identical both modes.
- `--kv f16`: `gen_sha 4a9dee8c4031`, banner
  `kv=f16 …114688` — exactly s149/s192 kvf16 numerics in the
  full stack; `--attn w`/`exact` under f16 complete;
  `--kv q8` rejected exit 1.
- Guard tests 13/13 extracted from generated `engine.rt` +
  CLI `--temp nan` rejects (s222/s234).
- Seeded sampling identical to v17 across the stack's gates
  (3 prompts × 3 configs, edges k=1/k=300/k=0, `--debug`
  top5+gen); gen_sha identical at `--load-threads` 1/2/4
  (s222).
- Perplexity leg: `archive/engine-v19-ppl/` (s224) `--score` output
  byte-identical to v17, ppl 23.2243 — full-vocab logsumexp
  path exercised, not just generation identity.
- QA baseline for candidate comparison: bench-qa v17
  28/30 (s205); candidate QA run is separate evidence, not
  claimed here.
- Exactly one `simplify` note,
  `attn_head_prefill_simd_f16` — the same note
  s149/s192/s228 carry; f32 originals clean.

## Gates owed before/with promotion

1. **Quiet paired run** (the adoption gate): archive/bench-quiet
   candidates incl. this dir, both `--kv` modes, vs
   v17/v19-topk, 7 rounds pp128/gen128 [VM t1]. Two honest
   no-runs so far (s190, s227): load gate passed transiently
   in attempt 2, contention returned mid-round, aborted —
   no numbers forced. Before retry, fix the gate (re-check
   per run / sustained ≤1.5) and run with no sibling workers
   active. The run must price: guard finite loop, parload t1
   concat (or re-stack parload2 first), f16 short-ctx
   neutrality. Adoption rule per s194: paired median
   > 1.000, min ≥ ~0.998; i16fix adopted on correctness
   regardless. Promotion without it is defensible
   (bit-identical default output; exposure is a possible
   sub-1% greedy regression) — Jon's judgement.
2. **Rule 11 notebook update** in the promotion PR:
   `ENGINE_DIR` → `engine-v19-full-kvflag`, candidate list
   refreshed; expected default `gen_sha` unchanged
   (`6f9867799d6f`), `--kv f16` expects `4a9dee8c4031`.
3. `kv16_load` inf/NaN non-preservation: assert or document
   (s188/s234 open item; f16 mode only).
4. Rebase future engine work onto the promoted `engine.rt`
   as the new base — do not stack an eighth transform.

## Known issues / notes

- Fused argmax (s153) skips logits, which silently breaks
  `--score` in any v19-class stack unless disabled under
  `--score` (found s192; s224 does exactly that).
- Default-mode greedy/seeded output is bit-identical to v17:
  no output-format, save, or KV migration in either
  direction. `--kv f16` output differs by design.
- GGUF loader accepts duplicate keys/tensor names and
  overlapping tensor extents (s236/s237 audits) — pre-existing
  v17 behaviour, not introduced here; strict-loader fix is
  separate work.

## Rollback

Promotion is a default-pointer change (notebook `ENGINE_DIR`,
docs, release notes). Rollback = point back to `engine-v17/`;
the v17 dir is untouched and default `gen_sha` is identical
either way. Caveats: rolling back re-exposes the i16 wrap and
the silent-corruption failure modes the guards close — if a
regression forces rollback, prefer `archive/engine-v19-topk/` (or
i16fix+topk minimal) over plain v17. `--kv f16` users lose
the flag on rollback; f32 remains exact.

## Reproduce

```sh
cd engine-v19-full-kvflag
bash build.sh     # transform + guard tests, bins to /tmp/s234
python3 check.py  # both-mode identity gates [VM t1]
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` (sha256
`ac2d9771…`), compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3). Evidence: `archive/engine-v19-full-kvflag/{README,gates.txt}`,
`archive/engine-v19-full/README.md`, `archive/engine-v19-topk/{README,gates.txt,bench.txt}`,
`archive/bench-sampler/README.md`, `archive/bench-quiet/runs-2026-12-27{,-attempt2}.md`,
`docs/ADOPTION-2026-12-27.md`, `docs/FINDINGS-2026-12-27.md`.

## Final-candidate update (s264)

s255 stacks s240 strictness on s252 combine (parload2+kvflag+
`--score`): `engine.rt` 8,011 lines sha256 `a690accd…59dc`,
867,200 B, one known `simplify` note, transforms 27/27.
Identity gates exact [VM t1/t2/t4 load]: gen_sha both modes
at load-threads 1/2/4, score 316/316 lines byte-identical
both modes, guards 13/13, six duplicate/overlap probes flip
to reject, Paris identical, bad `--kv` rejected. This closes
the s245 known issues: `--score` is in the candidate (argmax
disabled under `--score`) and duplicate/overlap GGUF drift
is rejected. Remaining gates: quiet paired re-bench both
modes (4 honest no-runs, still owed), `kv16_load` inf/NaN,
`--kv auto` threshold, notebook rule-11 on promotion.
Reproduce: `cd engine-v19-full-combine-strict && python3 check.py`.
Executable promotion steps: `docs/PROMOTION-CHECKLIST.md` (s283).

## Quiet-complete update (s286)

Quiet paired bench **complete** (s272, attempt 5, exit 0)
[VM t1]: v17 pp 47.86 / dec 23.00 tok/s; combinef32 paired
pp **1.012** [0.918, 1.120] / dec **1.033** [0.954, 1.068];
combinef16 paired pp 0.971 [0.939, 1.061] / dec **0.991**
[0.942, 1.024]; gen_sha gates PASS both modes. Read:
**no quiet regression**; medians suggest neutrality-to-small
gain (f32) and short-ctx neutrality (f16), but every range
straddles 1.0 — no settled speedup claimed, and the s194
min ≥ ~0.998 rule is not met on round minima, so promotion
remains Jon's judgement on median + identity + temp win,
not an automatic pass. Evidence:
`archive/bench-quiet/runs-2026-12-27-attempt5.md`.

Remaining before/with promotion: `kv16_load` inf/NaN,
`--kv auto` threshold, notebook rule-11 flip. Candidate
still **not shipped**; promotion is Jon's call.

## Final2 update (s355, after lean7)

Successor candidates stacked on combine-strict, all
identity-exact, none shipped, promotion still Jon's call
(packet `docs/PROMOTION-DECISION.md`, runbook
`docs/PROMOTION-EXECUTION.md` s335):

- `archive/engine-v19-optstrict-kvguard/` (s276/s277): wrong-typed
  optional GGUF keys and unimplemented semantic keys
  reject; `kv16_load` inf/NaN preserved. Quiet complete
  (s296) [VM t1]: f32 paired dec **1.033**, f16 dec
  **0.954** — short-ctx f16 cost real, f16 stays opt-in.
- `archive/engine-v19-shapepolicy/` (s299): quantized `ne0 % 256`
  policy; QA 28/30 identical to v17 (s315).
- `engine-v19-kvauto/` (s314): opt-in `--kv auto` T=4096,
  default f32 unchanged. Quiet complete (s332, attempt 8)
  [VM t1]: paired pp **1.014** / dec **1.040**
  [1.008, 1.076]; kvautof16 dec 0.960; gen_sha PASS both
  modes; QA 28/30 identical (s326), ppl byte-identical
  (s327), sampler temp decode 1.748–1.807× seeded-identical
  (s321). Promoting this form settles `--kv auto` T=4096
  opt-in — Jon's policy call, not taken here.

CI now builds the kvauto candidate (s333), validates the
Colab notebook prep (s334, still never run in Colab),
gates proved-crate CI drift (s343) and promotion prep
(s335/s354). Long-ctx KV-f16 speed still owed: fourth
memory-blocked honest no-run (s336) — schedule idle/Colab.
Foreign VNNI decode (~1.45× matvec quiet, s329) is a
separate trust decision, not bundled with promotion.

## Final3 update (s366, lean9)

Run summary: `docs/RUN-SUMMARY-2026-12-27.md` (s367).
Sampler final2 rerun (s365) [VM t1]: seeded-identical PASS,
controls k0/k300/greedy ~1.003–1.005, but paired temp
decode compressed to **1.285–1.501×** under severe
contention (absolutes ~8.3–8.8 tok/s vs ~24 quiet) —
magnitude hypothesis (1.70–1.85×) failed this rerun;
s321/s352 magnitudes stand. Candidate, quiet numbers and
promotion ask unchanged from final2: B+ kvauto if Jon
accepts opt-in `--kv auto` T=4096, else B optstrict.
Nothing promoted.
