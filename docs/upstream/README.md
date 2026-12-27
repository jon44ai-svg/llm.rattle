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

Non-asks (measured null, do not file): madvise
SEQUENTIAL/WILLNEED, load-time fadvise — see UPSTREAM-ASKS.md.
