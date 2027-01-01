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

## Results (2027-01-01, metadata only, $0, no downloads)

HF API note: direct `api/models/<repo>?expand[]=sha/tags` calls
succeeded intermittently through the VM proxy (siblings/blobs
expand stalls; detached/background processes get no network).
Confirmed live: `unsloth/Qwen3.5-4B-MTP-GGUF` HTTP 200, sha
`86835bf9949e4d14d6860f7910b1340ad4f271a9`, tags include
`qwen3_5`, `base_model:Qwen/Qwen3.5-4B`. Remaining existence
evidence is HF model-card/search metadata (URLs below), labelled
as such — no file was downloaded.

| target | MTP head? | evidence |
|---|---|---|
| Qwen3-0.6B Q4_K_M (shipped, on disk) | **No** | Header parse (`gguf-0p6b-header.json`): 310 tensors = 2 + 28x11, 32 KV, zero `mtp`/`nextn` KV or tensors, tied embeddings |
| Qwen3-1.7B / 4B Q4_K_M | **No** | In-repo dumps s167/s168: 310 = 2+28x11; 398 = 2+36x11; zero mtp/nextn strings |
| Qwen3.5-0.8B/2B/4B/35B-A3B | **Yes, 1 layer** | Card: "MTP: trained with multi-steps"; separate `unsloth/Qwen3.5-*-MTP-GGUF` repos (0.8B/4B/35B-A3B seen; 4B API-confirmed above). 0.8B GGUF: `block_count=25`, `nextn_predict_layers=1`, head `blk.24` (`nextn.eh_proj/enorm/hnorm/shared_head_norm`), Q8 file ~22 MB larger than non-MTP. 4B base `mtp.*` = 120.6M params. **Regular `-GGUF` repos strip it — future downloads must pick `-MTP-GGUF`** |
| Qwen3.8-27B / Flash-Next | **Yes** | 27B "ships its own MTP head"; Flash-Next 4B MTP head, `num_nextn_predict_layers: 1`, `mtp.*` weights, shared embed/head |
| Qwen4-35B-A3B (priority) | **Yes, 1 layer** | In-checkpoint MTP (SGLang NEXTN recipe); GGUF carries `blk.40.*` (30 tensors, `block_count=41`, `nextn_predict_layers=1`), also as sidecar `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (~2.0 GB) in unsloth repo; Qwen updated MTP weights 2026-12-07. Third-party acceptance claim 86-92% (unverified here) |

Sources: huggingface.co/unsloth/Qwen3.5-0.8B-MTP-GGUF,
.../Qwen3.5-35B-A3B-MTP-GGUF/tree/main,
EnclaveHost/qwen3.5-0.8b-mtp-gguf (geometry),
docs.sglang.io Qwen4-35B-A3B cookbook,
huggingface.co/datasets/PWHER/qwen4-35b-a3b-mtp-strata-logs,
1bit.gg speculative-decoding write-up (3.8-27B).

## Cheapest drafter assessment

- Shipped Qwen3 dense: no MTP to use. Standalone EAGLE-3 heads
  for 0.6B DO exist (H5 wrong): `Nicolassuez/Qwen3-0.6B-eagle3`
  (112 MB safetensors, H100 +73%), `GavinLucky/...SpecForge`,
  `ichsanlook/qwen3-eagle` (GGUF Q8 238 MB, CPU 0.47x — net
  regression on CPU). Cross-ref s768/s769; do not duplicate.
- Cost model, s425 verify curve c(2)=1.547/c(5)=4.091/c(8)=7.067
  [VM t1], speedup = E[tok/round]/(c(k+1)+k*d):
  k=1, d=0.10: alpha .60/.75/.85/.90 -> 0.97/1.06/1.12/1.15x.
  k=2 needs alpha>=~0.9 to clear 1.02; k>=3 loses at alpha<=0.9.
  Gate alpha at k=1, d=0.05: >=0.63. Exactness: greedy verify
  is output-identical; no KL approximation proposed.
- Verdict / gate: **kill for shipped Qwen3** (no head; EAGLE CPU
  evidence negative; verify curve unchanged). **Cheapest viable
  drafter today = zero-weight prompt-lookup/suffix (s774/s775),
  d~0.** For Qwen3.5+/Qwen4, in-checkpoint MTP is the cheapest
  drafter *when that trunk lands* (no second model; +22 MB at
  0.8B Q8) — reopen only with (a) `-MTP-GGUF` download authorised,
  (b) trunk correctness first (s170 order), (c) measured alpha
  and c(2) on target clearing modelled >=1.02 at k=1. Until
  then no engine work; s170 design's expected tensor names
  (`blk.N.nextn.*`, `nextn_predict_layers=1`) are now confirmed
  in the wild for qwen35/qwen4exp.

## Hypotheses checked

- H1 held: 310 = 2+28x11, zero mtp/nextn in shipped 0.6B header.
- H2 held (stronger than predicted): in-repo 1.7B/4B dumps prove
  absence inside the GGUF, not just sibling filenames.
- H3 held: Qwen3.5/3.8/Qwen4 all ship 1-layer MTP; signal is
  separate `-MTP-GGUF` repos / sidecar, regular GGUF strips it.
- H4 held: alpha gate 0.63 at k=1/d=0.05 (predicted ~0.65);
  k>=2 modelled <=1.02 unless alpha>=~0.9. No viable paid
  drafter on shipped target today.
- H5 failed: EAGLE-3 heads for Qwen3-0.6B exist (above); CPU
  evidence still negative, so verdict unchanged. Belief update:
  s768/s769 have real candidates to evaluate, not a blank field.
