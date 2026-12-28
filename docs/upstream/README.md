# Upstream issue drafts (s212, 2026-12-27)

Ready-to-file drafts for Open Rattle, one per ask in
[../UPSTREAM-ASKS.md](../UPSTREAM-ASKS.md) (s186). Each draft is
self-contained: paste title + body into the upstream tracker.
Evidence links point at llm.rattle dirs (paths relative to repo
root; pin to a commit when filing). All checks against pinned
compiler `01736db1`; bench numbers **[VM t1]** under contention —
paired ratios / instruction counts are the claims.

| Draft | Priority | File when |
|---|---|---|
| [01 vector f32→i32 cast](01-simd-float-int-cast.md) | P1 small | now |
| [02 advise_pages intrinsic](02-advise-pages.md) | P1 small | now |
| [03 mixed verdict / proved-library linking](03-mixed-verdict-linking.md) | P1 large | now (design discussion) |
| [04 --unproved + asm opt-in](04-unproved-asm-optin.md) | P2 | only if 03 deferred — reference 03 |
| [05 aarch64 + NEON/SDOT](05-aarch64-neon.md) | P3 large | when phone is a committed target |
| [06 f32 spec lemmas](06-f32-spec-lemmas.md) | P1 spec | now (s282) |

Non-asks (measured null, do not file): madvise
SEQUENTIAL/WILLNEED, load-time fadvise — see UPSTREAM-ASKS.md.

## Final evidence update (s271, 2026-12-27)

Final candidate `archive/engine-v19-full-combine-strict/` (s255) stacks
top-k sampler (temp decode 1.72–2.76x paired [VM t1 contended]),
i16-wrap fix, P0 guards 13/13, parload2, `--kv f32|f16`,
`--score` byte-identical both modes, and GGUF strict
duplicate/overlap rejects (106 probes, exactly six flips);
transforms 27/27, gen_sha exact both modes. None of this
removes the upstream asks: vector cast (01) still caps SIMD
quantizer, advise_pages (02) still blocks hugepage arena
(99.9% THP-coverable), mixed verdict (03/04) still blocks
proved asm in the unproved engine (`vpmaddubsw` count 0),
aarch64 (05) still blocks phone NEON. Quiet paired re-bench
completed s272/s296 [VM t1] (f32 dec 1.033, f16 0.954);
do not quote contended absolutes when filing. See
[FILING-PACKET.md](FILING-PACKET.md) (s338) for order,
s304 advise_pages downgrade, and freshness amendments.
