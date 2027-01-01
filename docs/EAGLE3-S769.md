# EAGLE-3 heads for Qwen on HF — check before training (s769)

Wave6, 2027-01-01. Jo approved $0, **no downloads**: Hugging Face API
metadata/search only (model search + per-repo metadata/config listing).
No engine, Quill, KV, or proved files touched. Question: does a usable
pretrained EAGLE-3 draft head already exist for a Qwen size we ship
(Qwen3-0.6B primary; 1.7B/4B secondary), and if we must train, what head
architecture is preferred?

## Local economics this is judged against (prior rows, not re-measured)

- Verify cost: c(3) = 1.534 decode steps [VM EPYC-9D25 t1] (s775);
  c(4) ≈ 2.94 vs the foreign-VNNI decode denominator, break-even draft
  acceptance α ≈ 0.73 at k=4 (s339, `docs/DEAD-ENDS.md` #10).
- Prompt-lookup (1.20 tok/round) and suffix drafting (s775, est. ≤1.006×
  on prose) are dead; only a real learned drafter with measured α above
  break-even reopens speculation.
- Expected tokens/pass for draft length k, per-token acceptance α:
  E = (1 − α^(k+1)) / (1 − α). Speedup = E / (c(k) + k·d), where d is
  draft-step cost in target-decode-step units. At k=3, c=1.534:
  α=0.75 → E=2.73, speedup 1.49× at d=0.10 but only 1.08× at d=0.33;
  α=0.65 → E=2.35, 1.28× at d=0.10, 0.93× (kill) at d=0.33.
  So draft-step cost d, not α alone, decides this on a 0.6B target.
- The lm_head trap at 0.6B: Qwen3 vocab 151,936 × hidden 1,024 ≈ 156M
  params — a full-vocab draft projection reads ~1/3 of a whole 0.6B
  target step (390.8 MB/tok, s785) per drafted token, i.e. d ≳ 0.3
  before the draft layer itself. A pruned draft vocabulary is therefore
  mandatory at this size, not an optimisation.

## Hypotheses

Written and committed before any HF query (rule 12).

- H1 (existence, family): HF hosts pretrained EAGLE-3 heads for Qwen3
  from the EAGLE/SpecForge ecosystem, but concentrated on larger sizes
  (8B/14B/32B class). Pass: ≥1 repo whose metadata/config names a Qwen3
  target; fail if search returns only EAGLE-1/2 or non-Qwen heads.
- H2 (exact match, shipped size): no head exactly matches the shipped
  Qwen3-0.6B target (hidden 1,024, vocab 151,936, same tokenizer), so
  0.6B would require training; a 4B (hidden 2,560) or 1.7B (hidden
  2,048) match is more likely than 0.6B. Pass/fail per size from config
  metadata (hidden size / target model name), never from repo title alone.
- H3 (metadata sufficiency): for any candidate, HF metadata alone
  (config.json fields via API, file list + sizes, license, last-modified,
  downloads) suffices to judge compatibility and download cost without
  downloading weights. Fail if configs omit hidden/draft-vocab fields.
- H4 (draft-vocab pruning): usable EAGLE-3 heads declare a pruned draft
  vocabulary (order 32k) rather than the full 151,936, keeping the draft
  projection ≤ ~35M params at hidden 1,024. Fail if candidates project
  full vocab (d ≳ 0.3 at 0.6B → economics above kill it).
- H5 (preferred architecture if training): a 1-layer EAGLE-3-style head
  (low/mid/high feature fusion → one decoder layer, direct token
  prediction, shared/frozen target embedding, pruned draft vocab,
  training-time-test multi-step unroll) beats the alternatives for us —
  Medusa-style parallel heads (lower α, no feature fusion), MTP modules
  (heavier, target must ship them; Qwen3-0.6B ships none here), and a
  separate small draft model (full second model step, d too large at
  0.6B). Judged on α potential per unit d and CPU-portability of the
  ops, not on GPU serving numbers.

## Method

HF API only: `GET /api/models?search=...` variants (EAGLE Qwen,
EAGLE-3 Qwen3, SpecForge Qwen, eagle3 qwen) and
`GET /api/models/<id>` (+ `?blobs=true` file sizes, config via
`/raw/main/config.json` text) for shortlisted repos. No weight files
fetched. Queries, counts, and candidate table recorded below verbatim
enough to reproduce.

<!-- RESULTS BELOW, appended after queries; hypotheses above unedited. -->

## Results (HF API metadata/search only, 2027-01-01; no weights downloaded)

Search `GET /api/models?search=eagle3 qwen3&limit=100` returned 100 repos
(limit-capped, so absence below is not proof of absence). Top by downloads:
`AngelSlim/Qwen3-1.7B_eagle3` 24,653; `RedHatAI/Qwen3-8B-speculator.eagle3`
22,477; `AngelSlim/Qwen3-8B_eagle3` 6,252; `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`
2,408; `AngelSlim/Qwen3-4B_eagle3` 1,596; plus 14B/32B/30B-A3B/235B heads from
AngelSlim, RedHatAI, nvidia, lmsys/SGLang, Tengyunw. No 0.6B head in that
top-100; two 0.6B heads found via web search of HF and verified by API below.

### Candidates for sizes we ship

| Repo | Target | Evidence (metadata/config/card) | Size | License |
|---|---|---|---|---|
| `Nicolassuez/Qwen3-0.6B-eagle3` | `Qwen/Qwen3-0.6B` exact | API: dl 170, mod 2026-07-29, `base_model:drafter:Qwen/Qwen3-0.6B`; config.json: `LlamaForCausalLMEagle3`, hidden 1024, 1 layer, intermediate 3072, heads 16/KV 8, head_dim 128, vocab 151936, **draft_vocab 32000**, bf16; card: SpecForge, aux layers 1/13/24, ttt_length 7, 85k-conv tool-calling-heavy mix, H100 SGLang 553→955 tok/s (+73%, steps3/topk1/draft4), deeper/wider loses | `model.safetensors` 112,090,960 B (~56M params) | apache-2.0 |
| `ichsanlook/qwen3-eagle` | Qwen3-0.6B | Card: 1 block hidden 1024, **60k draft vocab**, aux layers 2/14/25, trained 500 ShareGPT convs CPU; GGUF Q8 238 MB / F16 470 MB; own CPU bench 0.47× (len3) vs baseline | 238 MB Q8 | not verified |
| `AngelSlim/Qwen3-1.7B_eagle3` | Qwen3-1.7B | API: dl 24,653, mod 2026-01-13, `LlamaForCausalLMEagle3`; llama.cpp docs list it as supported `draft-eagle3` | `pytorch_model.bin` 274,132,734 B | custom `License_AngelSlim_model_and_dataset.txt` — read before use |
| `Lichen-Creator/Qwen3-1.7B_eagle3` | `Qwen/Qwen3-1.7B` | Card: 1 layer hidden 2048, draft vocab 32k, d2t/t2d, 274 MB bf16, apache-2.0, SGLang/vLLM verified, 2.135× RTX 4080 SUPER (GPU, not our denominator) | 274 MB | apache-2.0 |
| `AngelSlim/Qwen3-4B_eagle3` | `Qwen/Qwen3-4B` | API: dl 1,596; config: `Eagle3LlamaForCausalLM`, hidden 2560, 1 layer, intermediate 9728, heads 32/KV 8, vocab 151936, **draft_vocab 32000** | `model.safetensors` 436,899,680 B (~218M params) | custom AngelSlim license file |
| `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3` | Qwen3-4B-**Instruct-2507** (not plain 4B) | Card: SpecForge/EagleChat, acc_length ≈2.08 avg at 4 draft tokens (gsm8k 2.22, humaneval 2.29) | not fetched | apache-2.0 (card) |

Also: `huluhuluu/qwen3-1.7b-eagle3-*` SpecForge checkpoints (hidden 2048,
draft_vocab 32000, sliding-window variants) — research checkpoints, not
release heads. Qwen itself ships MTP/NEXTN heads only for larger models
(per Nicolassuez card); no official Qwen 0.6B head found.

### Draft-step economics with real head sizes (byte roofline, s785 denominator)

Draft params are dominated by the pruned lm_head (32k × hidden):
0.6B head 56M params → Q8 ≈56 MB, Q4 ≈28 MB read per drafted token vs
390.8 MB target step ⇒ d_bytes ≈0.14 (Q8) / 0.07 (Q4), before draft KV,
aux-capture, and launch overhead; realistic d ≈0.10–0.18.
At k=3, c=1.534: break-even α ≈0.53 at d=0.14; α=0.65 ⇒ ~1.20×,
α=0.75 ⇒ ~1.40×. That is a live gate, not a kill — **if** α on our
workloads (prose/code/chat, not tool-calling JSON) clears ~0.6.
ichsanlook's 0.47× CPU result does not refute this: its Q8 draft is
238 MB (d_bytes ≈0.61, 60k vocab + weak 500-conv training) inside
llama.cpp overhead — the byte model predicts its failure.
Economics improve with target size: 1.7B head Q4 ≈69 MB vs ~1.1 GB
target step (d≈0.06); 4B head Q4 ≈109 MB vs ~2.5 GB (d≈0.04) — but
1.7B/4B GGUFs are not on disk here (s710 gate), while 0.6B is shipped
and quotable. GPU speedups quoted on cards (+73% H100, 2.135× 4080)
do not transfer: GPU verify is near-free, our c(3)=1.534 is not.

### Preferred head architecture (if training, or choosing what to adopt)

1. **EAGLE-3 1-layer head, SpecForge format** (`LlamaForCausalLMEagle3`):
   low/mid/high aux-feature fusion (`fc` 3·hidden→hidden), direct token
   prediction, shared/frozen target embedding, **draft_vocab 32k with
   d2t/t2d**, ttt_length 7 training. Every credible Qwen3 head above is
   exactly this; ops are one standard decoder layer + two matmuls —
   portable to our kernels, no new op types. Draft-vocab size is the
   main CPU knob: 32k ⇒ lm_head 32.8M params at hidden 1024 (59% of
   head bytes); 16k would halve that at some α cost — worth an ablation
   only if training our own.
2. Medusa parallel heads: rejected — no feature fusion, no sequential
   conditioning, lower α per byte; nothing on HF for Qwen3 to adopt.
3. MTP/NEXTN: rejected for 0.6B — target ships none; heavier per step.
4. Separate small draft model: rejected at 0.6B — a second full model
   step makes d ≳0.5; external A100 data likewise shows a 0.6B draft
   slowing every run despite the highest acceptance.
5. Tree drafting (topk>1): rejected initially — Nicolassuez sweep and
   our c(k) curve both say verify cost outgrows acceptance; chain k=3,
   topk=1 first.

## Hypotheses checked

| # | Predicted | Measured (metadata only) | Verdict |
|---|---|---|---|
| H1 | Qwen3 EAGLE-3 heads exist, larger sizes dominate | 100-repo search cap hit; 8B–235B heads from AngelSlim/RedHatAI/nvidia/lmsys; 1.7B head is #2 by downloads (24,653) | Held |
| H2 | No exact 0.6B head; training needed | **Two** 0.6B heads exist; Nicolassuez is exact-target (hidden 1024/vocab 151936/draft 32k, apache-2.0, 112 MB) | **Failed — good news**: adoption probe possible before any training |
| H3 | Metadata suffices to judge | Config.json + file sizes + license + card resolved compatibility/cost for all shortlisted; AngelSlim license text itself not read (custom file) | Held, one caveat |
| H4 | Draft vocab pruned ~32k | 32,000 in every SpecForge/AngelSlim config checked; ichsanlook 60k is the outlier and its CPU result is the cautionary tale | Held |
| H5 | 1-layer EAGLE-3 preferred | All adoptable heads are that architecture; alternatives have no Qwen3 artifact or worse d | Held |

## Recommendation / next row

Do **not** train yet. Next row (needs Jo's download approval, $0):
**alpha probe of `Nicolassuez/Qwen3-0.6B-eagle3`** — 112 MB safetensors,
sha256-verify on download, apache-2.0. Hypotheses first; offline harness
(aux layers 1/13/24 capture + numpy/python draft forward, no engine
integration) measuring per-position α at k=3 on prose/code/chat fixtures
vs shipped 0.6B, plus draft-step byte/time pricing. Gate: α ≥0.60 and
projected speedup ≥1.15× at measured d (c(3)=1.534) ⇒ open engine
integration row (aux capture + draft TU + verify reuse); α <0.53 ⇒ kill
0.6B speculation again with evidence and revisit only at 1.7B/4B
(AngelSlim/Lichen heads, d≈0.04–0.06) once those GGUFs are on disk.
Risks to price in that row: tool-calling-tuned training mix may not
transfer α to prose; bf16→Q4/Q8 head quantisation α loss; draft KV and
aux-capture overhead inside d; exactness is by construction (target
verifies), so no KL gate — gen_sha identity is the gate.
