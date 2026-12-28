# diet2-s709 — exact quant/silu/norm diet round 2 on engine-v20-residue

Plan rank4 s709, priced by s699 reprofile
(`profile-residue-s699/`, pooled n=16 prof rounds
[VM t1 contended, shares only]): prefill TU 71.05%,
attn 9.90%, quant 7.13%, transpose 3.37%, qk 3.33%,
silu 3.15%, norm 0.58%, final 0.43%, resid 0.25%;
quant+silu+qk pool 13.23% of pp128. Decode TU total
85.40% (layer 64.57 + head-argmax 19.32), attn 10.53%,
glue-by-subtraction 0.21%. NOT DEAD #3 (no
SwiGLU+quantize fusion), NOT DEAD #27 (direct write is
contiguous token-major, not stride-T scatter).

Candidate = anchor-asserted transform of shipped
`engine-v20-residue/engine.rt` (TUs byte-identical),
exact forms only:
1. quantize_block: 256 scalar finite-guards fused into
   the SIMD amax pass (simd_eq self-check for NaN +
   abs>max-finite for inf, same fail() + message, before
   any output write; amax arithmetic/order unchanged).
2. quantize_block_into core (qs/bsums slices -> d);
   quantize_token_major writes qs/ad/bsums directly,
   deleting tmp Q8K + 256B copy + bsums copy per block.
   Same quantize arithmetic, bit-identical acts.
3. Prefill SiLU flat loop over n*ffn (per-element
   `(g/(1+exp(-g)))*up` identical).
4. rmsnorm_into output loop SIMD 8-lane
   `y=x*w*inv` lane-identical + scalar tail (ss order
   unchanged — SIMD ss would reassociate, excluded).
5. Decode residual adds SIMD 8-lane (per-element add
   identical) + scalar tail.
Excluded as non-exact (priced only): qk/norm ss SIMD
reassociation, approx-exp SiLU, attn changes (s697 TU
lane owns prefill kernel; attn 9.90% is next pool).

## Hypotheses

Before build/bench (rule 12), [VM t1] pp128/gen128
`--vnni all`, paired interleaved AB/BA vs shipped
residue ctl, A/A arm ctl/ctl:
- H1 identity: gen_sha `6f9867799d6f` every run both
  arms; Paris correct; check.py-equivalent modes
  (off/auto/all) gen_sha identical candidate. Any
  mismatch = kill, no KL rescue (exact claim).
- H2 prefill: paired pp128 candidate/ctl median
  1.01-1.05x (quant pool 7.13%: guard+copy removal
  est. 20-40% of quant bucket = 1.4-2.9% pp; silu
  flat + norm SIMD est. 0.2-0.8%). Gate (plan):
  >=1.02 median with A/A median 0.98-1.02 (contended
  widening noted if load>=2: A/A range reported,
  magnitude direction-only, promotion still needs
  clean-stratum paired win per plan §5) else park.
- H3 decode: paired decode median 0.995-1.02x (quant
  pool decode ~1.8%, resid SIMD small; no TU change).
  Kill: decode <0.99 median sustained.
- H4 KL: if H1 holds bitwise, KL vs shipped = 0.0 by
  construction (s685 harness spot-check if time);
  non-bitwise result voids exact claim regardless KL.

## Results

Identity [VM t1]: check.py ALL PASS — gen_sha
`6f9867799d6f` all `--vnni` modes (off/auto/prefill/
decode/all), f16 auto `4a9dee8c4031`, Paris every mode.
Exact claim holds; KL vs shipped = 0.0 by bitwise
identity (H4, no separate KL run needed).

VM paired bench: INCONCLUSIVE, killed after 3 rounds —
absolutes collapsed pp 15.8-23.7 tok/s [VM t1
contended, parallel lanes], A/A pp 1.22-1.39. No ratio
claimed from VM.

Clean stratum [GH Actions t1, run 52409406042, 9
interleaved AB/BA rounds + A/A arm, pp128/gen128
`--vnni all`, loadavg 0.72-1.04, gen_sha asserted
every run]: diet2/ctl pp median **1.0150** (range
0.9879-1.0541, wins 7/9), decode median **0.9987**
(0.9870-1.0027); A/A pp 0.9931, dec 0.9924. Absolutes
[GH Actions t1]: ctl pp med 182.44 / dec 22.49, diet2
186.24 / 22.51 tok/s.

## Hypotheses checked

- H1 identity HELD (ALL PASS above).
- H2 prefill PARTIAL, gate FAILED: 1.0150 median in
  pred 1.01-1.05 band but below pre-registered 1.02
  gate (A/A 0.9931 in gate). Per plan kill line:
  **PARK as standalone**; exact + decode-held makes it
  a stack/bundle candidate with s697 B-tile, not a
  promotion candidate (plan §5 needs pp >=1.05).
  No re-run to chase the gate.
- H3 decode HELD: 0.9987 in pred 0.995-1.02, kill
  line not triggered.
- H4 KL HELD by bitwise identity.
