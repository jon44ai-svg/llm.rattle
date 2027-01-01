# s752 AVX-VNNI ymm tier between AVX2/portable and AVX512-VNNI

Foreign-C, UNPROVED (same trust class as shipped vnni_decode.c /
vnni_prefill.c, s305 option B). Upstream Rattle has no ymm
vpdpbusd (only zmm, checked 2026-12-31), so a proved ymm tier is
blocked upstream; this prices/implements the foreign tier in the
shipped engine-v20-residue TUs. No promotion, no engine.rt change,
proved crates / Quill / KV / qwen4 untouched.

Dispatch ladder after this change (auto): AVX512-VNNI zmm >
AVX-VNNI ymm (VEX vpdpbusd, CPUID 7,1 EAX.4 + AVX2; Alder/Raptor
Lake class lacking AVX-512) > portable. `RATTLE_VNNI_TIER=ymm|zmm`
forces a tier for pricing/gates; forcing an unsupported tier makes
supported()=0 (portable fallback, never illegal instruction).
Same lane=row repack layout; ymm kernel processes the 16 lanes as
two 8-lane halves, identical integer S/M and per-lane f32 epilogue
association, so results should be bitwise = zmm tier.

## Hypotheses

Written before any build/bench of this change. Host [VM
EPYC-9D25 t1] has BOTH avx_vnni and avx512_vnni, so ymm is priced
by forcing it; target hosts (AVX-VNNI, no AVX-512) cannot be
measured here — ymm-vs-portable on this host is the proxy, and
absolute ymm numbers do not transfer to Alder Lake.

- H1 identity [VM EPYC-9D25 t1]: pp128/gen128 gen_sha exactly
  `6f9867799d6f` with RATTLE_VNNI_TIER=ymm --vnni all, and Paris
  in ymm mode; off/auto unchanged. Why: per-lane integer/f32 ops
  and accumulation order over blocks/sub-blocks are unchanged;
  only lane grouping (16 -> 2x8) differs.
- H2 ymm vs portable [VM EPYC-9D25 t1]: paired interleaved
  pp128/gen128 ymm/off median pp >= 1.10x and decode >= 1.10x
  (ik_llama PR #1446 reports +9-13% pp, tg flat vs their AVX2 R4;
  our portable tier is weaker than AVX2 R4, so both should clear
  the 1.02 keep line easily). Kill line: either median < 1.02x
  => kill tier, record priced blocker instead.
- H3 ymm vs zmm [VM EPYC-9D25 t1]: paired ymm/auto median
  0.55-0.90x pp and decode (half-width dpbusd, same bytes; decode
  partly bandwidth-bound so closer to 1). Dispatch must therefore
  keep zmm first in auto; ymm only fills the no-AVX512 gap.
  Falsifier: ymm >= zmm would mean re-pricing auto order.
- H4 no auto regression: auto/off paired medians within noise of
  shipped behaviour (auto still picks zmm; only tier-selection
  code added on the supported() path, cached).

## Hypotheses checked

Paired interleaved rotating-order x7 rounds, pp128/gen128,
taskset cpu3, bench flock, gen_sha asserted every run
(results.txt / results.json). Host speed roughly doubled
mid-bench (rounds 5-6 absolutes ~2x rounds 0-3; round 4 decode
outlier) — absolutes unquotable, paired medians are the claim.
First kernel cut (halves-sequential decode, B=16 interleaved
prefill) priced ymm/off pp 1.11 / dec 0.86 in one contended
round and was restructured (interleaved decode halves,
half-sequential prefill capped B=8) before the x7 run above.

- H1 identity: **held.** gen_sha `6f9867799d6f` exact in all
  21 runs (off / ymm-forced / auto), Paris all three modes,
  tensors=197 in ymm and auto. VEX ymm vpdpbusd present in both
  TUs (objdump).
- H2 ymm vs portable: **held, keep.** [VM EPYC-9D25 t1]
  ymm/off median pp **1.587x** (1.535-1.674), decode **1.444x**
  (0.734 outlier round, else 1.419-1.517). Both >> 1.02 keep
  line; tier kept.
- H3 ymm vs zmm: **pp held, decode failed upward.** ymm/auto
  median pp **0.704x** (0.692-0.788, in 0.55-0.90), decode
  **1.018x** (0.928-1.090, above predicted ceiling: decode is
  bandwidth-bound, ymm already saturates it). Auto keeps zmm
  first (prefill decides); no re-pricing.
- H4 no auto regression: **held.** auto/off median pp 2.270x /
  dec 1.400x, consistent with shipped zmm behaviour; auto path
  unchanged apart from cached tier selection.

Verdict: KEEP ymm tier in dispatch (zmm > ymm > portable).
Owed before any promotion/default claim on real target
hardware: an AVX-VNNI-without-AVX512 host run (Alder/Raptor
Lake) — this VM has both, ymm was forced; banner does not yet
name the tier (engine.rt untouched). UNPROVED foreign C;
proved ymm tier remains blocked on upstream ymm vpdpbusd.
