# Qwen4 tier C5 correctness hardening (s848, local/synthetic legs)

Plan: `docs/qwen4-tier-c5-c10-plan.md` C5. This dir holds the
local/synthetic legs; the pod leg (real-file KL by prompt class vs
ggml + tokenizer differential vs ggml on >=10k strings) is NOT
approved and parked in the README tail with its cap.

Legs:
1. s736 residual: root cause + fix in PR #466 (Jewel: RoPE pairing
   NEOX half-split, not interleaved; teacher max|dlogprob| pos0..10
   <=4.4e-5 vs 0.152 at pos1 pre-fix). Independently re-verified
   here [VM]: `trunk-qwen4-s736/check.py` 5/5, candidate rebuilt
   with fix, `engine-qwen4/check.py` H1-H6 PASS,
   `qwen4-synth-gate/check.py` PASS.
2. `check_tokenizer.py` — native encode at vocab 248320 from real
   shard-1 GGUF metadata vs ggml ids fixture (Paris rendered prompt,
   ggml session-1 ids in `qwen4-paris-s684/pod_paris.py`), chat
   assembly, special ids, edge-string roundtrip, 10k generated
   strings determinism+roundtrip (reference encoder; ggml
   differential is the parked pod leg). SKIP-clean without shard 1.
3. `check_kl_determinism.py` — synthetic-fixture KL(candidate ||
   oracle) by prompt class + determinism (repeat runs, --threads
   1/2/4 bitwise, --prefill bitwise, checkpoint/resume equivalence).
   Candidate binary must be built (`engine-qwen4/build.sh`); SKIP
   note if absent (CI python job has no compiler).

## Hypotheses

- H-C5.1 tokenizer: reference BPE (qwen2 pretokenizer) over real
  248320 vocab/merges reproduces ggml Paris prompt ids exactly
  (specials inserted, segments encoded). Falsifier: qwen4 pre
  pattern differs from qwen2 on this prompt (digits/contractions).
- H-C5.2 roundtrip: decode(encode(s)) == s for edge classes
  (Hebrew, code, math, emoji, whitespace runs, repeated tokens,
  special-token literal text) and 10k generated strings; encode is
  deterministic. Falsifier: byte-symbol gaps or merge-table
  inconsistencies at real vocab.
- H-C5.3 KL by class (synthetic): mean KL(candidate||oracle) per
  class < 1e-6 and no class >10x the prose class; max|dlogit|
  <=1e-4 (H1 bound) every class. Falsifier: a class (repeated/long)
  amplifies f32/quant divergence.
- H-C5.4 determinism: stdout bitwise identical across repeat runs
  and --threads 1/2/4 and --prefill; checkpoint+resume gen ids ==
  uninterrupted gen ids. Falsifier: thread-order float reduction
  or state serialization loss.

## Hypotheses checked

- H-C5.1 HELD [VM]: Paris rendered prompt ids == ggml fixture
  exactly (30 ids, vocab 248320, merges 247587, pre=qwen4;
  qwen2 pretokenizer suffices for this prompt).
- H-C5.2 HELD [VM]: 11 edge classes roundtrip exact, no special
  ids produced by encode; 10,000 generated strings roundtrip
  exact + deterministic.
- H-C5.3 HELD [VM synthetic]: KL mean by class prose 2.97e-12,
  code 2.99e-13, multilingual 4.29e-13, math 4.41e-13, repeated
  5.53e-12, long 6.60e-13; worst/prose 1.86x; max|dlogit| <=
  2.43e-05 every class; gen exact 12/12 every class.
- H-C5.4 HELD [VM synthetic]: repeat + --threads 1/2/4 +
  --prefill stdout bitwise identical (sha256[:12] 17f4f2aeb741);
  checkpoint (192,680 B) + resume gen ids == uninterrupted.
- s736 leg HELD [VM]: PR #466 check 5/5 re-run, teacher
  max|dlogprob| <=4.4e-5 pos0..10 (pre-fix pos1 0.152),
  candidate H1-H6 + synth gate PASS with fix.

## Parked pod leg (needs Jon cap)

Real-file: KL by prompt class vs ggml (prose/code/Hebrew/math/
repeated/long, teacher-forced), tokenizer differential vs ggml
>=10k strings, activation-quant KL before/after. Plan price:
pod ~$0.30-0.60 (one KL pod, cpu3g-16 class ~$0.64/hr, ~30-55
min incl. 32.9 GB download+sha). NOT approved; no spend without
Jon. Gate when run: KL mean/class within s733 tolerance (~0.2
top-logit; note s736 fix may tighten), no class >2x Paris baseline
0.0967, tokenizer ids 100% equal or named exceptions.
