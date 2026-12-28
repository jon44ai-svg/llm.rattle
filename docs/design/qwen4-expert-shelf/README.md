# Qwen4 expert residency: disk shelf design (s443)

Design only. No Qwen4 download tonight (Jon hard gate, 2026-12-28
overnight); nothing here was measured on a real Qwen4 file. This doc
answers: if/when the authorised 35B-A3B GGUF (CLAUDE rule 10: Q4_K_M /
Q5_K_M / Q6_K / Q8_0) lands, how do experts live partly on disk and
partly in RAM ("the shelf"), what does the arithmetic say about
decode speed on Jon's PC (16 GB RAM) and phone (12 GB RAM), and what
must be measured before anyone writes the loader?

## What is actually documented vs assumed

Documented in this repo: only the name "Qwen4 35B-A3B", the four
quants, and that today's loader clean-rejects MoE/hybrid tensor sets
(`archive/arch-audit/README.md`). No dims, layer count, expert count, top-k,
or intermediate size for Qwen4 exists in-repo. So everything below is
**parametric**: formulas in `P_total`, `P_active`, `L` (layers), `E`
(experts/layer), `k` (top-k), `h`, `m` (MoE intermediate), `bpw`
(bits/weight), with one illustrative parameter set plugged in:

- Scenario A (proxy, NOT a Qwen4 claim): `L=48, E=128, k=8, h=2048,
  m=768` — a 30B-A3B-class MoE shape, chosen because its expert pool
  lands near the "35B" in the name. If real Qwen4 dims differ, rerun
  `math.py` with the real numbers; conclusions are stated as
  thresholds, not point values.
- `P_total = 35e9`, `P_active = 3e9` from the model name itself.
- Quant bpw (GGUF block formats): Q4_K 4.5, Q5_K 5.5, Q6_K 6.5625,
  Q8_0 8.5. Q4_K_M/Q5_K_M mix some Q6_K tensors, so real files run a
  few % above the pure-bpw figure; treat file sizes as lower bounds.
- Bandwidths, each labelled: DRAM [VM t1] 38.10 GB/s triad measured
  (`archive/perf-roofline/`); PC/phone DRAM and all disk figures are
  **assumptions to measure**, stated inline. GB = 1e9 B throughout.

## Hypotheses

Stated before the arithmetic (CLAUDE rule 12); `math.py` is the
"experiment", `results.txt` its output. Each hypothesis is a design
assumption the arithmetic can kill.

- H1 (file/RAM fit): Q4_K_M 35B file ≈ 19–21 GB; dense+shared+
  router+embedding resident set ≤ 4 GB at Q4, leaving an expert
  cache of ≥ 8 GB on the 16 GB PC and ≥ 5 GB on the 12 GB phone
  after OS/KV/activations. Fails if dense share is much larger than
  the A3B name implies.
- H2 (resident ceiling): even with every expert resident, decode is
  DRAM-bound at `BW_dram / (P_active·bpw/8)` ≈ 22 tok/s [VM t1
  DRAM], ≈ 7–10 tok/s on phone-class DRAM at Q4. The shelf can only
  approach this, never beat it; Q8_0 shelf halves it.
- H3 (shelf viability, PC): with cache fraction `f ≈ 0.5` of the
  expert pool and hit rate ≥ f (any locality at all), miss traffic
  ≤ ~0.5 GB/token at Q4, so a ≥ 2.5 GB/s NVMe sustains ≥ 5 tok/s
  decode. Fails if routing is uniform AND disk < 2.5 GB/s effective
  on ~MB-size reads.
- H4 (phone marginal): phone cache fraction `f ≈ 0.35` and UFS-class
  storage (~1–2 GB/s effective assumed) cap decode at ~2–4 tok/s Q4
  unless hit rate ≫ f. Shelf on phone is a "runs at all" feature,
  not a speed feature.
- H5 (prefill is streaming, not caching): a prefill chunk of ≥ 256
  tokens touches ~all `E` experts per layer, so prefill reads the
  whole expert pool (~16 GB Q4 scenario A) per chunk pass regardless
  of cache; chunk size must amortise that or prefill is disk-bound
  below ~50 tok/s on NVMe.
- H6 (no-mmap is fine): Rattle std has no file mmap (OVERNIGHT
  2026-12-26 loader notes) but has `pread` (`read_exact_at`); expert
  loads are ~MB-size sequential reads into fixed slots, so a small
  pread thread pool at queue depth ≤ 16 saturates NVMe-class BW.
  mmap would buy nothing except page-cache policy we don't want.

## Design

### Residency tiers

1. **Always resident**: embedding/output head (tied if metadata says
   so), attention, norms, routers, shared expert if present. Small,
   touched every token, latency-critical.
2. **Expert cache (RAM)**: fixed-size slots, one expert (gate+up+down
   of one layer) per slot, `S` slots total with a per-layer quota
   `S/L` so one hot layer cannot evict another layer's working set.
   Slot size = max expert bytes at the chosen quant, page-aligned
   (2 MiB alignment if hugepage arena is available, else 4 KiB).
3. **Shelf (disk)**: the GGUF itself, read by `pread` at tensor
   offsets — no repacked shelf file in v1. GGUF expert tensors
   (`ffn_gate_exps` etc. in llama.cpp MoE layout) are already
   contiguous per layer with experts strided inside; one expert =
   3 strided reads (gate/up/down slices) or 1 read if a future
   repack interleaves them. Repack-to-shelf-file is a v2 optimisation
   gated on measured seek/stride cost, not assumed needed.

### Cache policy

- **Admission**: cache on second touch within a session (count-min /
  ghost-entry style), not first — one-off experts from a topic shift
  must not flush the hot set. Prefill touches do not admit (H5:
  prefill touches everything; admitting would thrash). Prefill may
  *count* frequencies to warm the profile.
- **Eviction**: LFU with periodic aging (halve counters), per-layer
  quota enforced. Pure LRU is wrong here: decode reuses experts with
  topic locality, and a long generation on one topic should pin its
  set even if individual reuse gaps are long.
- **Persisted profile**: per-(layer,expert) frequency counters saved
  beside the model; on startup, pre-load the top-`S` experts by
  profile before first token (shelf "warm start"), so session 2+
  starts at steady-state hit rate instead of cold.
- **Pinning**: experts above a frequency threshold are pinned for the
  session (never evicted); quota accounting counts pins first.

### Decode data path (per layer)

Router output for layer `l` is known only after layer `l` attention,
so same-layer expert loads cannot start earlier than the router —
but they overlap nothing unless we speculate. Three overlaps, in
order of value:

1. **Intra-layer**: issue all `k` expert loads (misses) in parallel
   across the pread pool; compute resident experts first, missed
   experts as they land (order-free: weighted sum). Stall = slowest
   miss, not sum of misses.
2. **Cross-token speculation**: previous token's routed set per layer
   is a strong predictor candidate (temporal locality — to measure,
   gate G2 below); prefetch predicted misses during earlier layers.
   Wrong guesses cost disk BW, not correctness; admission policy
   decides whether a speculatively loaded expert enters the cache.
3. **Lookahead router** (research, not v1): predict layer `l+1`
   routing from layer `l` hidden state. Only if G2 shows speculation
   is both needed and predictable.

Backpressure: if miss queue depth exceeds pool capacity, decode
stalls — that is the honest disk-bound regime, surfaced in stats
(hit rate, miss GB/token, stall ms/token), never silent.

### Prefill data path

Chunked prefill streams experts layer by layer: for each layer, load
each touched expert once, apply to all chunk tokens routed to it
(grouped GEMM / batched matvec), discard unless admission counts say
keep. Chunk size is the knob trading activation/KV memory against
expert-pool re-reads (H5 math below). Decode cache is not flushed by
prefill streaming (separate stream buffers, count-only admission).

### Quant choice for the shelf

Q4_K_M is the shelf quant: it is the only one whose expert pool
(~16 GB scenario A) gives `f ≥ 0.35` on both machines. Q6_K/Q8_0
pools (~24/31 GB) push `f` to ~0.3/0.25 on PC and miss traffic up
proportionally — viable only if measured hit rate ≫ f. A tiered
variant (hot experts Q6_K in RAM, cold Q4_K on shelf) doubles
bookkeeping and changes numerics per residency — rejected for v1;
revisit only with a quality gate (perplexity delta) attached.

### Stats / observability (non-negotiable, per silent-fallback rule)

Per session and per 100 tokens: hit rate, miss count, miss GB,
stall ms, prefetch issued/useful/wasted, cache occupancy per layer,
disk read GB/s achieved. `--shelf-stats` JSON line; a run that is
disk-bound must say so in its own output.

## Bytes and bandwidth math

All numbers from `math.py` → `results.txt`; formulas inline so the
doc stands alone.

### File and pool sizes

`bytes(P, bpw) = P · bpw / 8`

| quant | bpw | 35B file | 3B active/token |
|---|---|---|---|
| Q4_K | 4.5 | 19.7 GB | 1.69 GB |
| Q5_K | 5.5 | 24.1 GB | 2.06 GB |
| Q6_K | 6.5625 | 28.7 GB | 2.46 GB |
| Q8_0 | 8.5 | 37.2 GB | 3.19 GB |

Scenario A expert geometry: per expert per layer
`3·h·m = 3·2048·768 = 4.72M` params → 2.65 MB at Q4_K. Pool
`L·E = 6144` experts = 29.0B params = 16.3 GB at Q4_K. Routed
traffic per token `L·k·2.65 MB = 1.02 GB`; the remaining ~0.67 GB of
the 1.69 GB active figure is dense/shared/embedding-head traffic.
(35 − 29 = 6B non-expert params in scenario A, of which only ~1.2B
are per-token active beyond routed — the rest is embedding table
rows not touched per token except via the output head if untied.
This is exactly the H1 uncertainty: real dense share moves the
resident set, not the pool.)

### Cache fraction

RAM budget: PC 16 GB − OS/apps ~3 − dense resident ~2.5 (Q4,
scenario A incl. head) − KV/activations ~1.5 → **~9 GB cache,
f = 9/16.3 ≈ 0.55**. Phone 12 GB − OS ~3.5 − dense 2.5 − KV 1 →
**~5 GB cache, f ≈ 0.31**. (Budgets are assumptions; math.py prints
the sensitivity table for cache 4–12 GB.)

### Miss traffic and disk-bound decode ceiling

`miss_GB/token = (1 − hit) · routed_GB/token`;
`tok/s_disk = BW_disk / miss_GB/token`, capped by the DRAM ceiling
`BW_dram / active_GB/token` (H2) and by compute.

Hit-rate models: uniform routing ⇒ hit = f (worst case, no
locality). Any skew/locality ⇒ hit > f; how much is gate G2's
measurement, not an assumption. Table (Q4, routed 1.02 GB/token):

| hit | miss GB/tok | @0.5 GB/s (SATA) | @1 GB/s | @2.5 GB/s (NVMe) | @5 GB/s |
|---|---|---|---|---|---|
| 0.31 (=f phone) | 0.70 | 0.7 | 1.4 | 3.6 | 7.1 |
| 0.55 (=f PC) | 0.46 | 1.1 | 2.2 | 5.5 | 10.9 |
| 0.75 | 0.25 | 2.0 | 3.9 | 9.8 | 19.6 |
| 0.90 | 0.10 | 4.9 | 9.8 | 24.5→DRAM cap | DRAM cap |

DRAM caps (Q4, 1.69 GB/token): [VM t1] 38.10 GB/s → 22.6 tok/s;
PC assumed 25 GB/s effective → 14.8 tok/s; phone assumed 12 GB/s
effective → 7.1 tok/s. Compute may cap below DRAM on phone/PC —
unmeasured for MoE shapes, gate G3.

Latency check (serial-stall worst case): misses/token at hit 0.55 =
`L·k·0.45 ≈ 173` expert loads; if each layer stalls on its slowest
miss and loads within a layer run parallel, stall/token ≈
`L · expert_MB / BW_disk` = 48 · 2.65 MB / 2.5 GB/s ≈ 51 ms →
~19 tok/s latency ceiling, above the 5.5 tok/s bandwidth ceiling —
bandwidth binds first on NVMe, as designed. On SATA 0.5 GB/s the
same math gives 255 ms/token ≈ 3.9 tok/s latency vs 1.1 bandwidth —
still bandwidth-bound. Conclusion: parallel issue within layer is
sufficient; cross-token speculation only matters if measured disk
latency (not BW) dominates, e.g. high-latency USB storage.

Queue depth (H6): to sustain BW with request size 2.65 MB and
device latency `t`, QD = BW·t/2.65MB; at 2.5 GB/s and t = 1 ms,
QD ≈ 1. Even t = 10 ms needs QD ≈ 10. A 4–8 thread pread pool is
plenty; io_uring/mmap unnecessary for v1.

### Prefill

Experts touched per layer by a chunk of `B` tokens:
`E·(1 − (1 − k/E)^B)`. Scenario A: B=64 → 125.9/128 (98%);
B=32 → 112 (87%); B=16 → 82 (64%). So any practical chunk streams
~the whole pool: 16.3 GB per chunk pass at Q4. Disk-bound prefill
ceiling = `B · BW_disk / pool_GB`: B=512 @2.5 GB/s → 78 tok/s;
B=2048 → 314 tok/s (then compute/DRAM binds: active traffic
2048·1.69 GB from DRAM+disk mix). Prefill chunk ≥ 1024 recommended
on PC; phone B=512 @1 GB/s → 31 tok/s disk ceiling. Prefill also
*counts* routing frequencies for the persisted profile (free warm
start for decode).

### Cold start

Warm-start preload of top-S experts: 9 GB @2.5 GB/s ≈ 3.6 s PC;
5 GB @1 GB/s = 5 s phone. Acceptable; lazy-load alternative starts
at hit=0 and converges — offer both, default preload only if profile
exists.

## Gates before implementation (when download is authorised)

- G1 (shapes): read real GGUF metadata/tensor table; rerun math.py
  with real L/E/k/h/m and dense/expert split. Kill/adjust H1.
- G2 (routing trace): instrument any existing MoE runner (or a
  minimal router-only pass) to log per-layer top-k over ≥ 10k decode
  tokens of mixed prompts; compute hit(f) curve for LFU+admission
  policy offline. This single measurement decides PC/phone viability
  (H3/H4) and whether speculation is needed.
- G3 (disk + compute): measure sustained pread BW at 2.65 MB
  requests, QD 4–8, on Jon's PC SSD and phone UFS (cold cache);
  measure MoE matvec compute ceiling at scenario-A shapes on both.
- G4 (quality): shelf quant Q4_K_M perplexity vs Q6_K reference on
  the QA/perplexity harness; tiered-quant idea stays rejected unless
  this shows headroom.

Go criterion (proposed): implement v1 shelf if G2 hit(f_PC) ≥ 0.55
and G3 PC disk ≥ 2 GB/s ⇒ ≥ ~4.5 tok/s predicted decode Q4, vs
"does not fit in RAM at all" today. Phone shelf only if hit(f_phone)
≥ 0.6 or Jon accepts ~2 tok/s class.

## Hypotheses checked

Arithmetic only (`math.py` → `results.txt`); no model downloaded, no
disk or machine measured for this row. "Held" = the design assumption
survives its own math under scenario A + stated bandwidth assumptions.

- H1 held (conditional): Q4 file 19.7 GB pure-bpw lower bound
  (Q4_K_M mix ⇒ ~20–21 GB); scenario-A non-expert share 6.0B params
  but per-token dense remainder only 0.67 GB, consistent with a
  ~2.5 GB resident set if embedding is tied / head-only. Cache
  f = 0.55 PC (9 GB) / 0.31 phone (5 GB) of the 16.3 GB Q4 pool.
  Condition: real dense share and tied-ness are gate G1; an untied
  large-vocab head alone could add ~0.7 GB Q6-class resident.
- H2 held: DRAM ceiling Q4 = 22.6 tok/s [VM t1, 38.10 GB/s measured
  triad], 14.8 tok/s PC / 7.1 tok/s phone at assumed effective DRAM
  BW. Shelf decode is bounded by min(DRAM, disk, compute); Q8_0
  active traffic 3.19 GB/token roughly halves every ceiling.
- H3 held under its conditions: hit = f = 0.55 (uniform-routing
  worst case) ⇒ miss 0.46 GB/token, 173 expert loads/token;
  2.5 GB/s NVMe ⇒ 5.5 tok/s disk ceiling, below PC DRAM ceiling
  14.8 — disk binds, as designed. SATA-class 0.5 GB/s ⇒ 1.1 tok/s:
  shelf on SATA/HDD is a non-starter, stated plainly.
- H4 held: phone hit = f = 0.31 ⇒ miss 0.70 GB/token; 1 GB/s UFS
  ⇒ 1.4 tok/s, 2.5 GB/s ⇒ 3.6 tok/s, both under the 7.1 tok/s phone
  DRAM ceiling. Phone shelf needs hit ≫ f (gate G2) to be more
  than "runs at all".
- H5 held, stronger than stated: B=64 already touches 125.9/128
  experts/layer (98%); B=32 touches 87%. Prefill streams the pool
  (16.3 GB/chunk Q4) at any practical chunk; disk ceiling
  78 tok/s @ B=512/2.5 GB/s, 314 @ B=2048. Chunk ≥ 1024 on PC.
  Prefill must count-not-admit or it thrashes the decode cache.
- H6 held: QD to sustain 2.5 GB/s at 2.65 MB requests is ~1 at
  1 ms latency, ~9.4 at 10 ms. A 4–8 thread pread pool saturates
  NVMe-class BW; no mmap/io_uring needed for v1. Latency ceiling
  (parallel within layer) 19.6 tok/s @2.5 GB/s ≫ bandwidth ceiling
  5.5 — bandwidth binds first; cross-token speculation is optional
  v2, gated on G2/G3 showing latency dominance.

Verdict: design is arithmetically viable on PC+NVMe at Q4_K_M
(~5.5 tok/s worst-case-routing, up to DRAM/compute caps with
locality), marginal on phone, dead on SATA/HDD. Nothing here
authorises implementation: gates G1–G4 (real shapes, routing trace
hit(f), disk/compute measurement, quality) decide, and all need the
download Jon has gated. Next row when authorised: G1+G2 first —
they are cheap and kill or confirm H1/H3/H4 before loader code.
