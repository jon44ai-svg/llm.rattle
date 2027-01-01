# bias-s748 — w+B storage + seeded accumulator correction (Q6_K)

Row s748 (refill H ref #5, qpipe): "Adopt w+128 storage +
precomputed activation correction in accumulator seed"
(bias-correction elimination). Shipped `engine-v20-residue`
already stores weights unsigned for `vpdpbusd`, so there is
no sign fixup to remove; the only per-subblock correction
left is Q6_K: stored `u in [0,63]`, centred `w = u-32`, and
every kernel computes `acc - 32*bsum_j` after the dpbusd
chain (decode `matvec512` + `matvec512_q8k`, prefill
`laneB`). Q4_K has no acc correction (its min term is a
separate accumulator with different scale `dmin`, cannot
fold into the integer seed exactly) — untouched.

## Exactness bound (why B=96, not literal 128)

Literal w+128 stores up to `31+128 = 159`. `vpdpbusd`
saturates each pairwise product sum to int16; activations
`qs in [-127,127]` (quantizer cap, engine.rt), so a pair
can reach `2*159*127 = 40386 > 32767` — inexact.
Safe offset: `(31+B)*2*127 <= 32767` => `B <= 98`.
Candidate uses **B=96**: store `u+64 = w+96 in [64,127]`
(pair max `2*127*127 = 32258`, safe both signs), seed
`acc = -96*bsum_j` before the chunk chain, delete the
post-chain `sub`. Then `acc_final = sum((u+64)*a) -
96*bsum = sum((u-32)*a)` exactly, integer-identical S,
same f32 epilogue association. `vnni_embed_row` Q6:
`(int)stored - 96` replaces `(int)u - 32`. Repack
(`vnni_mat_create` + `vnni_prefill_create`, shared layout)
adds 64 to Q6 bytes only. Q4 bytes/kernels byte-identical
in behaviour. Foreign-C TUs remain UNPROVED; no proof
weakened, no promotion (Jo's call), notebook rule 11 not
triggered unless adopted into shipped engine.

Op delta per Q6 (rowgroup, block): J=16 subblocks, C=4
dpbusd each. Removes 16 `vpsubd` + acc zeroing; seed
broadcast `-96*bsum` replaces broadcast `32*bsum` (same
count). Net -16 vector ops per 64 dpbusd in Q6 kernels
only (head-argmax ~19% of decode per s709 profile, plus
Q6 layer tensors; prefill Q6 share smaller).

## Hypotheses

Written/committed before any probe, build or bench
(rule 12). Host [VM EPYC-9D25 t1], taskset cpu3,
pp128/gen128 `--vnni all`, paired interleaved AB/BA vs
shipped-residue ctl built from same tree, bench flock,
loadavg recorded; parallel night lanes => contention
expected, paired median only, absolutes unquotable.
Model Qwen3-0.6B-Q4_K_M.gguf sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`
(verified on disk vs docs/LLAMA-RESTORE.md).

- H0 saturation probe [VM EPYC-9D25 t1]: dpbusd pair
  (159,159)x(127,127) saturates to 32767 (not 40386),
  confirming literal w+128 inexact here; pair
  (127,127)x(127,127) = 32258 exact. Why: Intel/AMD
  VNNI pairwise int16 saturation semantics.
- H1 identity: gen_sha `6f9867799d6f` pp128/gen128 every
  run both arms, Paris correct, candidate check modes
  (off/auto/prefill/decode/all + f16 auto `4a9dee8c4031`)
  identical. Any mismatch = kill (exact claim, no KL
  rescue).
- H2 decode: paired median candidate/ctl **1.000-1.015x**
  (Q6 ~1/4 of decode TU time; -1 sub per 4 dpbusd in a
  bandwidth-bound GEMV caps gain ~1%). Keep gate (row):
  >=1.02 else kill-record.
- H3 prefill: paired pp128 median **1.000-1.020x**
  (compute-bound matmat, but Q6 share of prefill FLOPs
  smaller than decode head share). Keep gate >=1.02
  on either metric with the other >=0.99, else
  kill-record; no re-run to chase the gate under
  contention — if median in [1.01,1.02) with wide range,
  verdict is inconclusive/kill, not keep.
