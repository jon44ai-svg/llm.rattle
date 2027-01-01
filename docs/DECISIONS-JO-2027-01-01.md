# Decisions for Jo — 2027-01-01 (s884)

One reply accepts all defaults: `y`. Carve out by number, e.g.
`y except 6 no`. Nothing below is done until you answer: no default
flipped, no download, no spend. Evidence: `NIGHT-2027-01-01-SUMMARY.md`
(s879); ratios paired **[VM EPYC-9D25 t1, contended]** unless noted —
gate evidence, not quotable absolutes. Shipped engine stays
**engine-v20-residue**, `gen_sha 6f9867799d6f`.

## 1. smallt flip — [flip `--smallt exact` to default, after s871 rung guard lands]

Exact prefill, no 32-pad: bitwise-exact n=1..128; e2e n33 **1.82x**,
n48 1.27x, n65 1.38x, n100 1.25x, n1 9.42x (s856/s867/s868, gate
PASS). Only caveat n127 TU 0.987x — s871 guard routes that rung to
pad first, then flip. Risk: low (exact, flag stays as escape hatch
`--smallt pad`). Cost $0.

## 2. R4 — [quiet rerun first; no default yet, keep `RATTLE_R4` opt-in]

Eager R4 decode **1.084x** [9/9 >1.02], exact, but pp 0.93–0.98x,
load ~1.5x, RSS ~2x. `RATTLE_R4=lazy` fixes memory (bytes = off,
pp 0.991x); decode median 0.991x was steal-skewed, quieter rounds
1.055–1.100x (s746/s854/s870). Decision owed only after the quiet
rerun: lazy-as-default vs opt-in-only. Approving now = rerun only.

## 3. Regime tier — [auto default on ymm-capable hosts, opt-out flag]

Per-regime pick (decode ymm, prefill zmm) dec **1.037x**, pp 1.002x
vs zmm-auto, exact (s752/s857). Foreign-C VNNI stays UNPROVED and
labelled as such — same trust class as shipped v20 VNNI you already
approved. Owed regardless: a real AVX-VNNI-no-AVX512 host check
before claiming that class. Risk: dispatch picks wrong tier on an
untested CPUID combo; mitigated by exactness gate + opt-out.

## 4. PLD — [stay opt-in; default-on only if a structured/jsonl mode is declared]

`--pld` exact ids: jsonl/structured **1.72x** (alpha 0.906), code
1.000x, prose ~1.01 kill stands (s774/s862/s865). Default-on
everywhere would tax code/prose for zero gain; verify-pass cost
(m4/m1 ~2.0–2.15x) is the wall. Adaptive-k (s776/s880) may change
this — re-decide after s880 lands. Cost $0 either way.

## 5. intqk — [approve engine opt-in row, flag default-off, no default change]

Repacked-K int-QK + vector-exp spike: **1.93–2.20x** attention
ctx2048 vs f32+vexp, KL mean 2.9e-05 (s869/s872/s875). Fence:
scalar K-write 1.2–1.7 ms/token fails; the row must land the
vectorized quantize (~147 µs) first or kill-record. Integer-V
already killed (neutral atop vexp). Not exact — KL-declared opt-in
only, promotion is a separate later call.

## 6. EAGLE download — [approve 112 MB download + alpha probe, gate alpha ≥0.60]

Exact Qwen3-0.6B EAGLE-3 head exists: `Nicolassuez/Qwen3-0.6B-eagle3`
(SpecForge, apache-2.0, 112 MB safetensors, s769). Probe measures
acceptance alpha on our prompts before any training/engine work;
break-even alpha ~0.53, alpha 0.65 ⇒ ~1.20x projected. Download is
the only irreversible-ish step (disk only, sha256-verified, $0).
If alpha <0.60: kill-record, no training row.

## 7. Proved merge — [merge s622/s628 proved crates when CI-green; no engine promotion]

s622 (q8k transplant proved build) and s628 (i16 bounds crate) are
still unmerged (s882 board note). Merging proved crates ≠ promoting
an engine: shipped `gen_sha` unchanged, composition into the
foreign-C engine remains its own gated row (cf. s284/s121). Default
assumes proofs are not weakened in the merge — any weakened proof
stops and comes back to you.

## 8. Balance — [you print RunPod balance; no new spend approved here]

RunPod balance is unreadable from this VM (GitHub secret), so the
approved +$1 run and 20¢ tiny-test cap can't be reconciled
before/after from here. Known: Quill's failed Qwen4 pod ~$0.045,
deleted. Ask: paste balance (or approve a read-only balance check
route) so spend accounting closes. This doc approves **$0** new
spend; Qwen4 C5–C10 pod caps (~$0.30–1.50 each) and 1.7B/4B GGUF
downloads (s686/s710 gate) stay parked until you call them.
