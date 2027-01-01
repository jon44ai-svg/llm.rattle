# s868 exact-all: --smallt exact for any chunk (s856 follow-up)

Shipped s856: `--smallt exact` runs t_count=n only n<32;
n=33..127 still pads to ceil(n/32)*32 (33->64, 48->64,
65->96, 100->128 lanes). Candidate: drop the n<32 gate so
any chunk runs t_count=n when every layer weight is
vnni_pre_ok (TU exact any T>=1, min_t=4; tiled arm T<=128);
else shipped pad. Default unchanged (pad). No promotion;
s867 default-gate is separate. $0, [VM t1].

## Hypotheses (written before any run, rule 12)

Metric: paired interleaved ABBA e2e prefill tok/s, same
binary, `--smallt pad` vs `--smallt exact`, Qwen3-0.6B
Q4_K_M, ids = first n of ids_pp128, gen8, chunk auto(128,
single chunk), [VM t1], n=33/48/65/100. Gate: median
exact/pad >=1.02 at every n, gen ids identical every pair.

- H1 n=33: 1.25-1.7x. Exact 16+16+1 rungs vs pad 4x16;
  B=1 rung streams weights once (s856 n=1 e2e 32.8ms)
  vs a whole extra 32-lane pad half.
- H2 n=48: 1.12-1.30x. 3x16 vs 4x16 matmat (1.33 ideal),
  diluted by attn/quant/norm fixed-in-n costs.
- H3 n=65: 1.15-1.40x. 4x16+1 vs 6x16; B=1 rung cost
  as H1, pad waste 31 lanes.
- H4 n=100: 1.08-1.25x. 6x16+4 vs 8x16 (pad waste 28
  lanes, smallest relative waste 28/128).
- H5 exactness: gen ids identical pad vs exact all pairs
  (same lane kernels, integer S/M, pad lanes zero);
  pp128/gen128 gen_sha 6f9867799d6f both arms (128=pad).

## Hypotheses checked ([VM t1] contended loadavg ~2.2-4.2, results.txt)

Paired ABBA 7 rounds/n, median exact/pad prefill tok/s.
Absolutes unquotable (contention); ratios paired only.
n=100 first sweep aborted on bench assert (EOS stopped gen
at 4 ids, ids equal); rerun after fix + runtime restart.

- H1 held, stronger: n=33 median 1.8155 (1.70-2.39),
  predicted 1.25-1.7. Pad lanes cost ~full compute price.
- H2 held: n=48 median 1.2685 (1.20-1.31), pred 1.12-1.30.
- H3 held, stronger: n=65 median 1.3775 (1.27-1.53),
  pred 1.15-1.40.
- H4 held, stronger: n=100 median 1.2508 (0.88-1.45,
  round0 steal spike; other 6 rounds 1.18-1.45),
  pred 1.08-1.25.
- H5 held: gen ids identical pad vs exact all 28 pairs;
  pp128/gen128 ids sha equal pad/exact/default
  (78028ad31720 by comma-join method; canonical
  6f9867799d6f not reproduced even on default arm here,
  so not an s868 effect); Paris exact arm.

Gate PASS >=1.02 every n. Shipped behind existing
`--smallt exact` flag, default pad unchanged, no
promotion/default flip (Jo). Caveat from s867 TU sweep:
exact-all weakest near block tops (n=127 TU 0.987) —
a rung-aware guard (exact only when pad waste >= ~8
lanes) is the follow-up if default flip is considered.
