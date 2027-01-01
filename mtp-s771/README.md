# s771 — Do target Qwen checkpoints ship MTP heads? Cheapest drafter?

Scope (Jo, $0): on-disk GGUF metadata + HF API metadata only.
NO downloads (no model/config/index files), no engine/Quill/KV/proved
changes. Targets = shipped Qwen3-0.6B Q4_K_M (on disk,
`~/workspace/models/`), validated Qwen3-1.7B/4B Q4_K_M (files no
longer on disk; HF metadata), priority later targets named in repo
docs: Qwen3.5-0.8B/2B/4B/35B-A3B, Qwen3.8-27B/Flash-Next,
Qwen4-35B-A3B (unsloth GGUF repos + Qwen base repos where named).
Prior art: s170 design (unverified, gated), s169/s200/s425
speculation NO-GO (verify cost c(2)=1.547, near-linear [VM t1]).

## Hypotheses

Written 2027-01-01 before any probe. Never edited after results.

- H1 shipped 0.6B: GGUF header has no `*.nextn_predict_layers`
  key and no `nextn`/`mtp` tensor; tensor count = 2 + 28*11 = 310
  pattern scaled to its layer count (tied embeddings). Why: Qwen3
  dense release predates Qwen MTP shipping (Qwen3-Next onward);
  s167 1.7B dump already showed exactly 310 = 2+28x11, no extra
  block. Falsifier: any nextn/mtp name or count surplus.
- H2 Qwen3-1.7B/4B GGUF repos (HF API siblings): no MTP/nextn
  file in sibling list; same dense Qwen3 generation as H1.
  Caveat pre-registered: sibling filenames cannot prove absence
  *inside* a GGUF; only the 1.7B in-repo dump (s167) does that,
  4B in-repo dump checked for the same.
- H3 later targets (3.5/3.8/4): at least one ships MTP, visible
  in HF API metadata as an `mtp`/`nextn` sibling filename, a
  separate MTP GGUF, or config/card fields mentioning MTP /
  multi-token / nextn. Why: Qwen3-Next (s792 note) ships MTP and
  s170 expected Qwen3.5+ to follow. Falsifier: no such signal in
  any later-target repo metadata — then existence stays
  unverified (metadata-only scope cannot see inside a GGUF),
  not "absent".
- H4 cheapest drafter economics: even if MTP exists, modelled
  speedup with s425 measured verify curve c(2)=1.547 [VM t1]
  and any draft cost d>=0.05 needs per-token acceptance
  alpha >= ~0.65 at k=1 to clear the 1.02 keep gate
  (E=(1+alpha)/(c(2)+d) >= 1.02). At alpha=0.85, k=1 gives
  <=1.16x before MTP-block/head cost realism; larger k is worse
  under near-linear c(N) (c5=4.091). So cheapest *viable*
  drafter today is none / prompt-lookup-class (d~0, s774/s775
  territory), and MTP only reopens if verify cost drops
  (sub-linear c(N)) or alpha is measured >=0.8 on target.
  Exactness: greedy verify = output-identical by construction;
  no KL approximation is being proposed.
- H5 HF search for standalone Qwen MTP/EAGLE drafter repos
  returns nothing clearly matching the shipped 0.6B/1.7B/4B
  trunk+tokenizer (cross-ref s768/s769, not duplicating them);
  any hit is recorded verbatim, not assumed compatible.

## Method (planned)

1. Parse on-disk 0.6B GGUF header only (KV + tensor names/dims,
   no tensor data read beyond header): script `probe.py`.
2. Re-read s167/s168 in-repo dumps for 1.7B/4B tensor census.
3. HF API `GET /api/models/<repo>?blobs=true` for each target
   repo: siblings (name+size), config, cardData, tags. Plus
   `GET /api/models?search=...` for MTP/EAGLE drafter discovery.
   Metadata JSON only; save raw responses under `hf/` for audit.
4. Cost model from s425 c(N) + H4 formula; verdict + gate.
