# s606 — rope kv f16 fuse

Code-read first: shipped `qk_norm_rope_kv` already
writes f16 KV directly from RoPE output (no f32
staging for K; s146/s234). The remaining unfused cost
is 64 scalar `f32_to_f16` calls per KV head-token
(branchy RNE incl. subnormal loop) after `to_array()`.
Prior art found before building (amendment): s423
already built branchless Simd<u32,16> `kv16_store`
(exact, f16 paired 1.0261 [VM t1] candidate) and
s572 bundle confirm priced it DiD ~1.0 — excluded.
Rebuilding the same convert class would re-price a
priced null. Candidate therefore does NOT touch
s606 code; this row closes on evidence.

Share prior (s673): qk_norm_rope_kv 3.27% pp /
1.17% dec, and only in `--kv f16`/`auto>=4096`
(default f32 pays nothing). Bundle-sized by the
<3% rule unless the f16 delta surprises.

## Hypotheses

Before any build/bench [VM t1]:

- H1 premise: direct f16 write already shipped
  (s146/s234 code-read) and vector convert already
  priced DiD ~1.0 (s423 exact 1.0261 candidate,
  s572 confirm exclude). No new mechanism named.
- H2 share: qk bucket 3.27% pp / 1.17% dec (s673)
  is norm+RoPE+KV combined, f16-only convert is a
  fraction of it, default f32 pays zero — below
  the 3% standalone gate.
- H3 verdict: KILL as standalone speed row,
  priced-null; resurrect only bundled into a
  future KV-layout candidate (s423 kv16_store is
  the exact form to reuse). Engine f16 gen_sha
  pin still checked via candidate check.py.

## Hypotheses checked

- H1 HELD (code-read + prior rows): direct f16
  write shipped; s423 kv16_store exact, s572 DiD
  ~1.0 excluded. No new mechanism.
- H2 HELD: share below standalone gate (s673).
- H3: KILL standalone, priced-null. Candidate
  f16 gen_sha `4a9dee8c4031` verified in check.py
  (untouched path). Resurrect only bundled into a
  KV-layout candidate reusing s423 kv16_store.
