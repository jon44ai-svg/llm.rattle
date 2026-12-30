# hermes rat10 pricing batch — s567 s617 s619 s600 s611 s597 (2026-12-31)

Claimed row batch (PR #430): s581, s708, s420, s567, s617, s598,
s610, s619, s597, s611. This doc closes six of them as **priced
verdicts / design outcomes with no engine change**, citing the
existing evidence each row inherits (s714 already established that
pricing rows may close this way: "priced verdict, no engine
change"). No bench, probe, build or download was run for these six;
no numbers are new here — every number is a citation to a committed
evidence dir, listed inline. Nothing is promoted; shipped engine
`engine-v20-residue` and its defaults are untouched.

The other four rows are separate: s581 (Actions rerun, PR #434 +
dispatch 52856284274), s420 (Actions ctx4096 bench, PR #436 +
dispatch queued behind s581), s708 (gated on s581 outcome, tracked
separately), and s598/s610 pricing, which wait on the s420 decode
result and land as an addendum to this doc.

Label note: all quoted shares are [VM t1] (s699/s714 profile
shares, contended; shares only) and all quoted timed ratios keep
their original labels; nothing is compared across machines.

## Method (pricing, no runs)

For each row: (1) re-read the row's own gate/kill line on the board
and its plan entry (`docs/plan-2026-12-28/`), (2) collect the
integrated evidence already on main (archived candidate READMEs,
profile shares, pricing JSONs, engine dispatch code), (3) apply the
Amdahl bound against the row's pre-registered gate, (4) choose one
honest disposition: priced-out, superseded, or design-closed. Where
the bound is below the gate by more than the measured noise floor,
the row is closed with the bound stated; where a prerequisite gate
(Jon approval, missing host, live candidate) is unmet, the row is
closed only if the mechanism is priced to zero at the shipped
stratum, and the unmet prerequisite is recorded for re-open.

## Per-row outcomes

| row | title | disposition | bound/gate | action |
|---|---|---|---|---|
| s567 | attn kvouter quiet pp512 | priced-out (bound below gate) | ceil pp128 1.0030 (s714) vs gate 1.02 | close done, no rerun |
| s617 | kvread cvtph candidate | superseded by s716 | f32 stratum 1.000x (s714) | close done, live part s716 |
| s619 | kv block layout | design-closed (no design) | DEAD #14 + s486 negative loop order | close done, design-only row |
| s600 | qk ss parallel candidate | priced-out (t1 + Amdahl) | pp qk 3.33% → <=1.034 even if deleted; dec 1.27% → <=1.013 < 1.02; t1 1.000 | close done |
| s611 | q8tail engine confirm | priced bytes-only park (s500 candidate) | dec 0.6745x f16, prefill 0.5892x, dnll +0.0094 | close done, flag-only gated |
| s597 | prefill tile partition | priced-out at shipped auto stratum | 1.000x on VNNI auto path (dispatch code) | close done, fallback only |

### s567 — attn kvouter quiet pp512 → priced-out, close done

Row gate (board note): promotion candidate only if exact AND paired
pp medians B/A >= 1.02 AND B/A2 >= 1.02 AND A2/A 0.98-1.02 AND
spread <= 10% (`perf-attn-kvouter-s567/README.md`). Three engine
attempts [VM t1] were inconclusive (OOM/gate-starved; same-binary
control swung 0.70-1.72), pre-registered gate not met.

Independent bound already on main: s714 `perf-attn-pricing-s714/`
pooled s699 attn share 9.90% of pp128 / 10.53% of decode
[VM t1 contended, shares only]; s464 micro bounded kvouter
attn-neutral (paired 1.0049/1.0926 vs A2 control 1.0213/1.0133,
mins ~parity); s502 found kv-outer parity order never helps.
`pricing.json` records the derived ceiling: kvouter attn effect
<= 3% of attn => **pp128 <= 1.0030** (s714 H2(a)); at pp512, with
s464's ~18% share, <= ~0.6%. That ceiling is an order under the
row's 1.02 gate. Hermes's claim note proposed rebasing and running
a quiet Actions bench; the bound makes that rerun unable to clear
the gate, so the honest close is the priced verdict the row
inherits, not a 4th inconclusive engine attempt.

Disposition: **done, priced-out**. kvouter form stands attn-neutral
(micro bound of record; engine never cleared the gate). No quiet
rerun owed for this form; a materially different attention form
needs a new row with hypotheses first. No engine change.

### s617 — kvread cvtph candidate → superseded by s716, close done

s714 `perf-attn-pricing-s714/README.md` H2(c): cvtph touches only
the f16 KV read path — shipped default is f32 and the s699 stratum
is f32, so **1.000x** there; f16 decode is already 0.954-0.960x
f32 quiet at short ctx (s296/s332), so cvtph would first have to
repay that. s714 H5 filed `s716` (cvtph/guardless long-ctx f16
exact, scoped s617, gate ctx4096 paired) and the overnight plan
§5 item 3 records "s716 supersedes s617's live part".

Evidence on the mechanics: `archive/perf-kvread-s506/README.md`
shows shipped `kv16_load` is a branchless shift trick + inf/NaN
guard (~10 vector ops per 16 elems), not F16C; ctx4096 f16 KV is
470 MB/token vs 940 MB f32, with implied effective ~13.5-14 GB/s at
ctx4096 f16 vs 38.10 GB/s DRAM triad [VM t1 quiet]. s716's note
adds: cvtph is zero at f32 pp128/gen128, s506 fullcvt 1.81-1.94x
attn f16 ctx>=2048, guardless 1.34-1.39x [VM t1], exact on finite
(NaN payload differs), and it needs Rattle F16C intrinsic exposure
(upstream ask) or a proved inf/NaN semantics call from Jon.

Disposition: **done, superseded**. The live long-ctx part is
s716's row; s617 closes without an engine change (zero at the
shipped f32 default stratum). Re-open only through s716.

### s619 — kv block layout → design-closed, close done

Board note: design-only row, needs s610/s611/s617 verdicts first;
layout change is irreversible-ish. Plan 09: "needs s610/s611/s617
verdicts first; design-only row".

Verdict inputs now on record: s617 closed superseded (live part
s716, needs F16C/semantics); s611 priced bytes-only park (no
engine flag; s500 candidate decode 0.6745x f16, prefill 0.5892x);
s610 is priced separately against the f32 shipped stratum (only
f16 path, 1.000x at default). No live long-ctx KV mode candidate
exists to lay out. s714 H2(d) additionally puts the layout family
in DEAD-ENDS #14 territory: slab reuse neutral in s464/s502/s567
forms; query-blocking spill-dead s419/s464 0.70-0.81x [VM t1].
And s486 (`archive/perf-cacheblock-s486/README.md`) measured the
loop-order cousin on the shipped repack decode matvec: exact but
**every blocked form loses** — streaming rgp2 0.73-0.76 Q4/0.73-0.76
Q6, rgp4 0.52-0.59, rgp8/16 0.41-0.50, k-outer 0.40-0.44;
resident 0.80-0.95 — mechanism: shipped order gives 3-5 clean
sequential field streams, any panel/K-outer order strides 8 KiB
chunks by nb*8192 B and multiplies concurrent streams by G with no
reuse to compensate.

Disposition: **done, design-closed — no layout change proposed**.
This row's design-only deliverable is the negative design verdict
with the above bounds. Re-open only if a long-ctx KV mode
candidate (q8tail or head-hybrid form) is actually greenlit into
the engine with a flag and a measured long-ctx win; then layout is
designed against that engine flag, not ahead of it.

### s600 — qk ss parallel candidate → priced-out, close done

s699 pooled shares [VM t1 contended, shares only]
(`profile-residue-s699/README.md` H4): qk is **3.33% of pp128**
and **1.27% of decode**. Amdahl ceilings: deleting qk entirely
gives pp 1/(1-0.0333) = **1.0345** and decode 1/(1-0.0127) =
**1.0129**. Decode therefore cannot reach the 1.02 gate by any qk
change alone; pp would need ~59% of qk removed (and a parallel
form at t1 is exactly 1.000x by construction — one stream). The
qk ss parallel candidate is a threading form; plan 09 says
"parallel form distinct; t2-dependent" and it belongs to the t2
decision (s704), whose evidence did not land clean (all 3 RunPod
slots inconclusive, A/A IQR > 3%, numbers not quotable; s704
still blocked on an unquota'd machine). s699 H3 also notes that
SIMD reassociation in qk/norm is NOT identity-safe — an exact
parallel form cannot reassociate ss without changing gen_sha.

Disposition: **done, priced-out**. No t1 candidate (1.000x);
threading value belongs to s704 and is bounded at <=1.034 pp /
<=1.013 decode even in the deletion limit. No engine change.
Re-open only if t2/t4 threading is decided on clean hardware AND
a new row names an exact qk parallel mechanism with its own gate.

### s611 — q8tail engine confirm → priced bytes-only park, close done

The engine confirm already exists on record: `archive/perf-kvq8tail/`
(s422 flag-only design + replay proxy) and
`archive/engine-v19-kvq8perdim/README.md` (s500 engine candidate
`--kv q8tail`, K q8 per-dim 32-block, V q8 per-row, f16 tail96
ring, token-sequential prefill). s500 measured [VM t1 contended,
pp512/gen18 substitute]: q8tail/f16 decode ratio **0.6745**
(predicted 0.65-1.05, held at low edge), prefill ratio **0.5892**
(token-sequential by design), gen agreement 18/18, Paris
bit-identical to f16 at cap<=96; `--score` Gettysburg (315 scored)
f16 mean_nll 3.088904 / q8tail 3.098277 → dnll +0.009373 (+0.94%
ppl), within the 0.01 pass line but ~3x the <=0.003 expectation;
cap4096 allocated 61,341 B/token = 1.870x smaller than f16; modes
untouched (f32/f16 pins exact; bad kv names reject). s422 proxy
quality at ctx~1.1k passed with 5x KL margin; G-APPROX gates
(ctx1k/4k ppl, quiet paired speed) remain owed.

Plan P6-05 kill line (`docs/plan-2026-12-28/06-attention-kv-session.md`):
"decode <0.80x f16 @4096 (then bytes-only for ctx>=16k targets,
document and park)" — s500's 0.6745x is below it, and the plan
also says q8tail is flag-only, never `auto`, and needs **Jon's
gating approval** for approximate KV in the shipped engine.

Disposition: **done, priced — bytes-only candidate parked**. No
engine integration into `engine-v20-residue`; shipped default f32
unaffected (1.000x). s611 is discharged by s500's in-engine
existence + ppl point and the P6-05 kill line; a future q8tail row
needs Jon's flag go-ahead plus the chunk-aware prefill conversion
and quiet ctx1k/4k ppl/speed rerun. No downloads, no promotion.

### s597 — prefill tile partition (absorbs s566+s586) → priced-out at shipped stratum

Row family: s468 row-group scheduling probe (`archive/perf-prefill-rowgroup-s468/README.md`):
exactness proven for G=32/64/128/block-major, both Q4 n4/Q6 n8
kernels, gen_sha `6f9867799d6f`; **speed unmeasured** — all speed
hypotheses inconclusive under loadavg 8.68-13.49, decode A/A
control failed its band, gate 1.03 not cleared; "row-group
scheduling stays an open, exactness-cleared lever, neither adopted
nor closed". s486 (`archive/perf-cacheblock-s486/README.md`)
measured cache-blocking loop order in the shipped repack decode
matvec: exact, every blocked form loses 25-60% streaming; rejected.
s566 (rowgroup g64 quiet) and s586 (cacheblock rgp confirm) were
merged into this row by plan 09.

What changed since s468: shipped `engine-v20-residue` dispatches
prefill `matmat_any` to the foreign VNNI prefill TU whenever
`vnni_pre_ok` holds — `t_count >= vnni_prefill_min_t() == 4`
(`engine-v20-residue/vnni_prefill.c:29`) and `cols/256 <= 64`
(`engine-v20-residue/engine.rt:2109-2113, 6162-6171`), and
`matmat_any` asserts `t_count % 32 == 0` (line 6160). On the
default `--vnni auto` path on VNNI hosts, every prefill matmat call
therefore takes the TU path (lines 6168-6177), so the portable
n4/n8 tile row-group code the s468 variants modified is **never
executed** on that stratum: effect exactly 1.000x. s699 pooled
shares agree with the TU dominance: TU 71.05% of pp128, whole
non-TU pool 13.23% [VM t1 contended, shares only]. The only stratum
where a portable tile partition could matter is a non-VNNI fallback
host (or an explicit `--vnni off` run); s468's speed there is
unresolved, and no fallback-host denominator exists on the Actions
or VM strata this project measures on. s486's mechanism (strided
loop order multiplies streams, no reuse for weights read once)
applies against any row-group/cache-block order in these kernels
until a host-specific measurement says otherwise; nothing in repo
shows one.

Disposition: **done, priced-out at the shipped default stratum**
and no further quiet rerun is owed for the VNNI-auto path (it
cannot execute the portable partition code). If a non-VNNI target
host is ever added, re-open a new row naming that host with
hypotheses first and its own fallback-path bench; exactness is
already cleared by s468, so only speed is missing there. No engine
change, no promotion.

## What is not claimed

- No new benchmark numbers; all figures above are citations to
  committed dirs and keep their original machine/thread labels.
- s714 s699 shares are [VM t1] contended, shares only; used only as
  Amdahl ceilings, never as speed claims.
- s567's engine neutral closure was never measured; this close is a
  bound verdict (ceiling 1.003 vs gate 1.02), not an engine result.
- s597 is priced out only for the VNNI-auto default stratum; the
  fallback-host question is explicitly left open, not claimed
  negative.
- s611 stays a flag-only candidate with gates owed; nothing was
  integrated or downloaded.

## Hypotheses checked (pricing doc)

Written for this doc before the board updates: each disposition
must be derivable from evidence already on main, with the gate or
kill line quoted from the row or plan, and with the bound stated
against the row's own gate. All six sections above cite committed
paths; no run was needed or made. The remaining batch rows
(s598/s610 after s420, s708 after s581) are handled separately and
not folded into the table above.
