# s706 embedding Q6_K row dequant micro — priced-null gate (s155)

Claimed 2026-12-29 ~02:45 IST, branch quill/s705-s706-unblock.
s155 (jewel, blocked) not edited. Shipped decode embed path is
vnni_embed_row (engine-v20-residue/vnni_decode.c, TU layout,
scalar gather, exact portable expression d*sc*(u-32)); fallback
embed_row/q6k_at per-element. s699 profile: embed = 0.01% of
decode [VM t1 contended, shares only].

## Hypotheses

- H1 (priced null): even a 4x faster embed row saves <=0.01% of
  decode (Amdahl: share 0.0001, infinite speedup ceiling 0.01%),
  below any promotion gate; verdict KILL/park embed optimization
  regardless of micro ratio, unless micro shows shipped row cost
  inconsistent with s699 share by >10x (then share re-measure is
  the finding, not an optimization).
- H2: Shipped vnni_embed_row scalar gather at h=1024 (4 Q6 blocks)
  costs 0.2-2.0 us/row [VM t1 contended] hot-cache; a vectorized
  variant (AVX2/512 widening of the same layout) is 1.5-4x faster
  bitwise-identical. Why: 1024 scalar byte gathers + 2 mul each vs
  64-128 vector ops; gather stride lane*4+k defeats contiguity.
- H3: Portable q6k_at per-element form is >=2x slower than shipped
  TU gather (bit unpack per element), confirming shipped path is
  already the fast fallback ordering; identity: all three arms
  bitwise equal on synthetic Q6 blocks (bad=0).
- Gate: paired interleaved micro via bench/harness manifest
  (rule 14), A/A arm; kill line pre-registered: Amdahl ceiling
  <0.05% decode => close s706 done-kill, s155 closable by jewel
  against this evidence, no engine change.
