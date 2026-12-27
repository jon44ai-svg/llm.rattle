# Release notes — engine-v19 candidate (s213, 2026-12-27)

**Status: candidate, not shipped.** Shipped engine remains
**engine-v17** (Qwen3-0.6B Q4_K_M). The candidate is
`engine-v19-topk/` (s189); promotion is Jon's call — decision
packet in `docs/ADOPTION-2026-12-27.md` (s194), recommendation
there: promote, gated on one quiet paired run. All bench numbers
below are [VM t1] paired same-round ratios under sibling
contention; absolutes are not quotable and nothing compares
across machines.

## What's in

Five stacked anchor transforms on v17, each anchor-asserted by
its own `transform.py` stage (labels normalised between stages,
no functional text touched):

| stage | task | change |
|---|---|---|
| engine-v18-i16fix | s181 | exact split-16 i16 reduce; fixes a reachable wrap in v17 (32·15·127 = 60960 → −4576 through the real quantizer) |
| engine-v18-fusedrope | s146 | fused QK-norm + RoPE + KV append (`qk_norm_rope_kv`) |
| engine-v18-argmax | s153 | fused greedy argmax on the Q6 repack path; sampling/`--debug` keep full logits |
| engine-v18-simdquant | s183 | SIMD `quantize_block`, bit-identical (micro memcmp); only 1.11× — Rattle has no vector f32→i32 cast, see `docs/UPSTREAM-ASKS.md` |
| engine-v18-topk | s182 | threshold-select top-k sampler for `temp>0, 0<k≤256`, replacing a full sort of ~151.6k candidates/step |

`engine.rt` 6770 lines, sha256 `52bee7fe…`; binary 755,944 B
(v17 ref 747,656 B as built in s189). Still an unproved build
(`--unproved -O3`, pinned compiler); promotion changes the
default, not the proof status. No proof weakened anywhere.

Variants, not this candidate:

- `engine-v19/` (s184) — same stack minus topk. Redundant if
  v19-topk promotes; keep as record or delete, cosmetic.
- `engine-v19-kvf16/` (s192) — v19-topk + f16 KV storage.
  **Numerics change, not bit-identical** (`gen_sha 4a9dee8c4031`
  vs `6f9867799d6f`); KV 114,688 vs 229,376 B/token, quality
  gate s188 verdict FLAG. Separate decision, separate notes;
  runtime flag-gating is infeasible (cache element type is
  static), so it ships as its own dir or not at all.

Not stacked, deliberately: fusedgateup (no measurable gain),
fusedswiglu (do-not-ship, kills autovectorisation), ppl
(`--score` is a tool, s83).

## Headline results

- **Temp/top-k decode ~1.7×**: v19-topk paired **1.667×**
  [1.602, 2.333, 1.667] temp0.7/k40 pp128/gen64 [VM t1
  contended]. Sampler alone (s193, v18-topk): paired decode
  **1.72–2.76×** across k5–k256, temp 0.7–1.0, controls
  (greedy/k0/k300) 0.98–1.01. Short-prompt temp>0 TTFT also
  benefits (k5 paired prefill 2.025× at pp64 — first-token
  sampling is inside prefill timing).
- **Greedy speed: unresolved.** Paired dec 0.932
  [0.831–1.011], pp control 1.074 — straddles 1.0; stage
  ceilings each ≲1.6% are below the contended noise floor.
  No greedy speedup is claimed in these notes.
- **Correctness fix**: the i16 wrap above is reachable in
  shipped v17 and exact-fixed here at ~0 cost.

## Gates passed [VM t1]

- Zero `simplify` notes, v19-topk and v17 ref builds.
- Greedy bit-identical: pp128/gen128 `gen_sha 6f9867799d6f`,
  ids identical; Paris identical ("The capital of France is
  **Paris**."), gen ids identical in every bench run.
- Seeded sampling identical to v17: 3 prompts ×
  (0.7,k20,s42)/(0.7,k40,s7)/(1.0,k5,s123) gen24; edges k=1,
  k=300 fallback, k=0 full-softmax; `--debug` k=3 top5+gen
  identical. s193 re-confirmed seeded-identical across its
  8-config sweep.
- Per-stage gates in each `engine-v18-*/README.md` (memcmp,
  oracle, and regression tests per stage).

## Gates owed before/with promotion

1. **Quiet paired run** (the adoption gate): add v19-topk to
   `bench-quiet/` candidates and run 7 rounds pp128/gen128
   [VM t1]. Harness refuses at loadavg1 > 1.5; the 2026-12-27
   attempt (s190) never got a quiet window — no numbers were
   forced. Adoption rule: paired median > 1.000, min ≥ ~0.998;
   i16fix adopted on correctness regardless; a median in
   [0.998, 1.000] against the temp win is Jon's judgement call.
   Promotion without it is defensible (bit-identical output;
   exposure is a possible sub-1% greedy regression) — see s194.
   Minimal-stack alternative if preferred: i16fix+topk only.
2. **Rule 11 notebook update** in the promotion PR:
   `ENGINE_DIR` → `engine-v19-topk`, candidate list refreshed;
   expected `gen_sha` value unchanged (`6f9867799d6f`).
3. Rebase future engine work onto the promoted `engine.rt` as
   the new base — do not stack a sixth transform.

## Known issues / notes

- Fused argmax (s153) skips logits, which silently breaks
  s83 `--score` in any v19-class stack; whoever merges
  `--score` in must disable fused argmax under `--score`
  (as under `--debug`) — found in s192, documented there.
- Greedy/seeded output is bit-identical to v17, so there is
  no output-format, save, or KV migration in either direction.
- KV-f16 open items (quiet short-ctx speed, one `simplify`
  note, `kv16_load` inf/NaN non-preservation) belong to the
  s192 candidate, not this one; listed in s194 Decision 2.

## Rollback

Promotion is a default-pointer change (notebook `ENGINE_DIR`,
docs, release notes). Rollback = point back to `engine-v17/`;
the v17 dir is untouched and `gen_sha` is identical either
way. Caveat: rolling back re-exposes the i16 wrap — if a
greedy regression ever forces rollback, prefer the
i16fix+topk minimal stack over plain v17.

## Reproduce

```sh
cd engine-v19-topk
bash build.sh        # transform + build v19-topk and v17 ref
python3 check.py     # gates vs v17 ref
python3 bench.py     # paired bench [VM t1], ROUNDS env
```

Model `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` (sha256
`ac2d9771…`), compiler
`~/workspace/openrattle-01736db1/rattle/build/rattle`
(unproved -O3). Evidence: `engine-v19-topk/{README,gates.txt,bench.txt}`,
`bench-sampler/README.md`, `bench-quiet/runs-2026-12-27.md`,
`docs/ADOPTION-2026-12-27.md`, `docs/FINDINGS-2026-12-27.md`.
