# Upstream filing packet (s338, 2026-12-27)

One-pass packet for Jon to file (or not file) the six drafts in
this dir. **Nothing here is filed; filing is Jon's call.** Drafts
01-06 remain the paste source; this file is order, cross-refs,
freshness fixes, and the record to fill in after filing.
Evidence pin at packet time: llm.rattle main `c5f296b`,
compiler `01736db1`. Re-pin evidence links to the filing-day
commit before pasting; never quote contended absolutes.

## Recommended order

| Seq | Draft | Action | Why now / why not |
|---:|---|---|---|
| 1 | [01 vector f32→i32 cast](01-simd-float-int-cast.md) | file | P1 small, general Simd hole, fully measured (0 `vcvttps2dq`, qs ~82% [VM t1]) |
| 2 | [06 f32 spec lemmas](06-f32-spec-lemmas.md) | file | P1 spec, four independently landable lemmas; unblocks quantizer/softmax proof surface |
| 3 | [03 mixed-verdict linking](03-mixed-verdict-linking.md) | file as design discussion | P1 large, north-star blocker: proved asm cannot execute in unproved engine (`vpmaddubsw` count 0); foreign VNNI prototype now prices the workaround (below) |
| 4 | [02 advise_pages](02-advise-pages.md) | file only if Jon wants the surface anyway; **priority dropped** | s304 quiet stream: huge/nohuge paired median **1.003** at 85.4% THP coverage [VM t1] — s156's 0.82-0.87 did not reproduce for the decode-relevant pattern. If filed, lead with the null, not the old win |
| — | [04 unproved asm opt-in](04-unproved-asm-optin.md) | hold | Only if 03 is deferred upstream; then file referencing 03 |
| — | [05 aarch64/NEON](05-aarch64-neon.md) | hold | Only when phone is a committed target |

## Freshness amendments to paste into drafts

Drafts were written before the quiet benches; append, don't
rewrite history:

- **All:** quiet bench is no longer owed. s272 attempt 5 and
  s296 attempt 6 completed exit 0 [VM t1]: combine/optstrict
  f32 paired dec **1.033** (ranges straddle 1.0 — no settled
  greedy gain, no regression); f16 dec 0.991 (s272) / **0.954**
  (s296), short-ctx default-on unsupported. Candidates since:
  `archive/engine-v19-shapepolicy/` (s299) and `engine-v19-kvauto/`
  (s314), identity-exact, not promoted; shipped remains v17.
- **02:** add s304 null (above) and downgrade the ask from
  measured-win to surface-completeness. Do not paste the
  0.822/0.869 stream ratios as the headline.
- **03/04:** add foreign-workaround price: s317/s329
  `perf-vnni-decode/` exact foreign VNNI, quiet paired
  c_matvec **0.694/0.690** [VM t1] (~1.45x matvec, layout
  1.417x), gated on Jon's labelled-unproved trust decision
  (`../DISPATCH-FOREIGN-TRUST.md`, s305). That is the cost of
  no mixed verdict: speed exists, proof cover does not travel.
- **01/06:** unchanged evidence; s281 quantize harness and
  proof harnesses (s306/s318/s330) are tested-not-proved and
  must not be described as machine-checked when filing.

## Pre-file checklist

- [ ] Jon approves filing each draft (per-draft, not blanket).
- [ ] Evidence links pinned to a llm.rattle commit; compiler
      pin `01736db1` stated in each body.
- [ ] Every bench number labelled [VM t1]; contended absolutes
      removed, paired ratios / instruction counts only.
- [ ] No "proved" wording for foreign-C, harness, or
      paper-proof work.
- [ ] 04 not filed alongside 03; 05 not filed without phone
      commitment; 02 carries the s304 null if filed at all.

## Filing record (fill in after filing)

| Draft | Filed date | Issue URL | Upstream response |
|---|---|---|---|
| 01 | | | |
| 02 | | | |
| 03 | | | |
| 04 | | | |
| 05 | | | |
| 06 | | | |
