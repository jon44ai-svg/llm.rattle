# perf-tu-multiacc-s676 — multi-accumulator TU matvec micro (P2-05)

Wave2 worker C, s676. Micro only: no engine change, no promotion,
no downloads. Foreign-C VNNI TU form is UNPROVED (Jon-approved
surface, shipped `engine-v20-vnni`); this dir reimplements the
current decode TU inner form standalone (`vnni_decode.c`
`matvec512`: lane=row16, per-j single `acc` dpbusd chain of
C=8 chunks Q4 / C=4 Q6, serial S/M mullo-add per j, ab-broadcast
prep + bsum recompute included identically in every arm) and
prices multi-accumulator variants against it, bitwise-exact.

Variants (integer S/M addition is associative; f32 epilogue
association/order per block unchanged, so bitwise identity is
the exactness gate, plus a scalar oracle on a small shape):
- `base`  current TU form, single acc chain per j.
- `acc2`  chunk chain split into 2 independent accs per j.
- `acc4`  chunk chain split into 4 independent accs per j
  (Q6 C=4: one chunk per acc).
- `jpar2` 2 j-groups interleaved, partial S/M per group.
- `jpar4` 4 j-groups interleaved, partial S/M per group.
- `g2`    2 row-groups (g16) interleaved, base inner form.

Shapes (Qwen3-0.6B classes): Q4 q 2048x1024, Q4 gate
3072x1024, Q6 down 1024x3072, Q6 head shard 32768x1024
(streaming; full head 151936x1024 priced by shard scaling in
the aggregate). Aggregate = decode-token-weighted sum
(q/k/o/gate/up Q4 x28, v/down Q6 x28, head x1, using measured
per-shape times; k/o/v proxied by q/down shapes as labelled).

Method: serial benches only, `taskset -c 3` [VM t1], paired
interleaved AB/BA rounds per variant vs base in one process,
load gate: wait for loadavg1m < 2 (bounded), else run labelled
paired-only/contended and absolutes are unquotable. Files+tail:
`run.log`, `results.json`.

## Hypotheses

Written before any build/run in this dir (CLAUDE rule 12).
Lane02 P2-05 prior: micro time 0.88-0.96 Q4 / 0.92-1.00 Q6
[VM t1]; s285 counter-prior: 4-acc maddubs c4/c1 0.86-1.04
[GH Actions t1], single acc saturates there.

- H676a exactness [VM t1]: every variant bitwise identical to
  `base` on every shape (memcmp bad=0), and base bitwise vs
  scalar oracle on the small shape. Why: integer reassociation
  only; f32 epilogue untouched.
- H676b Q4 paired speed (base/variant time) [VM t1]: best of
  acc2/acc4/jpar2/jpar4/g2 on gate+q shapes 1.00-1.10, median
  variant 0.98-1.05. Why: vpdpbusd latency ~5cyc vs throughput
  1-2cyc leaves chain stalls only where loads keep up (resident
  2-3MB weights); ab/w load ports cap the gain.
- H676c Q6 paired speed [VM t1]: best variant 0.98-1.06 on
  down, 0.97-1.03 on head shard. Why: shorter chain (C=4),
  epilogue-heavier; head is DRAM-streaming so ILP cannot help.
- H676d aggregate decode-token-weighted paired speed [VM t1]:
  best variant 0.99-1.07. Gate (lane02 P2-05): >=1.05 paired
  exact to propose engine integration; honest kill if <1.02
  (record form-specific null, cf s285); 1.02-1.05 = park,
  quiet/Actions confirm owed before any engine row.
- H676e A/A control [VM t1]: base-vs-base paired median
  0.99-1.01; if outside, all ratios that session are
  inconclusive beyond the A/A spread.

## Hypotheses checked

Pending run.
