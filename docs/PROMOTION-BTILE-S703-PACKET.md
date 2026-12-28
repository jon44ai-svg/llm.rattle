# Promotion packet: engine-v20-btile (s703, DRAFT — no flip yet)

Status 2026-12-29 ~01:55 IST: **ready for RunPod slot 2**
(s701). Shipped pointer stays `engine-v20-residue`. This
packet prepares the §5 decision; it does not promote.
Jon's conditional approval (2026-12-29 00:44 IST, plan
`docs/overnight-2026-12-29-plan.md` §5, reprio #1 PR #380):
promote without him iff identity + KL parity + paired win
pp>=1.05/dec>=0.99 + CI green + rollback, else park/kill.
Slot 3 (s702) carries the stacked exact candidate; the flip
waits for slot2 confirmation and/or coordinator word.

## Candidate

`engine-v20-btile` = shipped `engine-v20-residue` + ONE
change: foreign-C VNNI prefill TU dispatch tile cap B8 Q4 /
B4 Q6 vs greedy B16 (`vnni_prefill.c`; engine.rt, decode TU,
headers byte-identical). Landed PR #386, merge `b1f5462`,
CI green (run 52410237554: python, unproved, proof suites,
foreign-TU ASan/UBSan). Foreign-C TU remains UNPROVED
(Jon-approved surface, oracle/gen_sha gated); no proof
weakened. s698 g4 is KILLED (PR #382) and not in the stack;
s709 diet2 landed separately (PR #388) — stacking btile+
s709 for slot 3 needs its own combined candidate + identity
re-check, not assumed here.

## §5 gates

1. Identity suite — PASS [VM t1 contended, load-independent]
   check.py ALL PASS: gen_sha f32 `6f9867799d6f` all
   `--vnni` modes (off/auto/prefill/decode/all), f16 auto
   `4a9dee8c4031`, Paris every mode, tensors=197 non-off.
   `engine-v20-btile/gates.txt`.
2. KL parity vs residue — PASS, bitwise. s685-shape harness
   (`engine-v20-btile/kl_parity.py`, 32 alice pos 16..47,
   `--vnni auto`, attn simd): KL btile||residue and reverse
   mean/max 0.0, flips 0, max |logprob diff| 0.0, f32 and
   f16. `engine-v20-btile/kl_results.json`.
3. Paired speed win — PASS on [GH Actions t1] clean stratum,
   pending RunPod slot2 cpu5c confirmation. Run 52410563374
   (AMD EPYC 9V45, 7 interleaved rounds, residue A/A in
   gate 0.984-0.990, identity_ok all shapes,
   `engine-v20-btile/results-actions.json`):
   - pp128 btile/residue **1.1852** (gate 1.05), tg128
     **0.9905** (gate 0.99, at edge, within A/A noise)
   - pp512 **1.1248**, tg512 **1.0066**
   - Medians: pp128 278.4 vs 238.2 tok/s; tg128 43.7 vs
     45.1; pp512 209.0 vs 185.8; tg512 41.5 vs 41.3.
   - ggml same run: ggml/residue pp128 0.9685 / tg128
     1.3447 / pp512 1.1427 / tg512 1.4625; btile/ggml
     ~1.22 / ~0.74 / ~0.98 / ~0.69. North star NOT reached
     (decode gap on this stratum; not comparable to s648
     Xeon stratum ratios).
   - [VM t1 contended] paired pp median 1.1691 (6/7 wins)
     but A/A 0.9477 outside gate: inconclusive, not quoted
     for the gate (README H4).
4. CI green — PASS for candidate PR #386. Pointer-flip PR
   must re-run CI green + notebook sync (rule 11) +
   promotion-prep checks at flip time.
5. Rollback — revert flip PR, restoring `engine-v20-residue`
   pointer; recorded here and in STATUS at flip time.

## Slot 2 ask (s701, cpu5c only per reprio #1)

Carry baseline+candidate: residue A/A preflight (IQR <=3%
or abort inconclusive, counts), then paired interleaved
btile vs residue vs ggml t1, pp128/pp512 + gen128 + ctx512
decode, gen_sha `6f9867799d6f` + Paris asserted every run.
Confirm pp>=1.05 and decode>=0.99 (tg128 was at the gate
edge on Actions). If slot2 fails either: park btile, no
flip, evidence appended here. If slot2 passes: slot3 stacks
exact wins only (btile + any gated stack), then flip per §5.

## Hypotheses

Written before slot2 runs (rule 12).

- HP1: slot2 [RunPod cpu5c t1] btile/residue pp128 paired
  1.10-1.25, pp512 1.05-1.18. Why: Actions 1.185/1.125,
  micro 1.53-1.71 discounted; stratum variance priced.
- HP2: slot2 decode paired 0.99-1.01 both shapes. Why:
  decode TU untouched; Actions tg128 0.9905 = A/A noise.
- HP3: slot2 identity gen_sha exact + Paris every run;
  any mismatch kills the flip regardless of speed.

## Hypotheses checked

(Pending slot2/slot3; append, never rewrite HP1-HP3.)
