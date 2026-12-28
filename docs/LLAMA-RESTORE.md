# llama.cpp reference — s164 / s165 / s166 (done, same-machine [VM t1])

Status 2026-12-27: **done.** Claude ran the llama.cpp side on a cloud
Xeon (PR #144, `archive/bench-llama-ref/`); Quill then reran it on this VM
against the committed [VM t1] outputs of ours, so the comparison below
is same-machine. Verdict: **numerics only, no misalignment** — prompt
ids identical on every prompt/text, top-1 4/4, ours inside the spread
between two llama.cpp configs, greedy splits only at near-ties.
VM outputs: `archive/bench-llama-ref/out-vm/`; cloud outputs: PR #144
`archive/bench-llama-ref/out/` [cloud Xeon t1] (cross-machine, superseded by
the VM rerun for the verdict, kept as a second-backend data point).

## Pin (one reference build everywhere)

| item | pin |
|---|---|
| llama.cpp | official prebuilt **b13368**, tag commit `7b923e60af99239b876f33c192b736623ab573cf` — the build every fair bench used |
| tarball | `llama-b13368-bin-ubuntu-x64.tar.gz`, 24,501,903 B, sha256 `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83` |
| headers | shallow clone of tag `b13368` (same commit), headers only |
| VM backend | `libggml-cpu-zen4.so` (prebuilt per-CPU dispatch) |
| model | `Qwen3-0.6B-Q4_K_M.gguf` sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| s164 text | `bench-perplexity/text.txt` sha256 `9e3902db6c85b822bf9929758428036395ad4ea680f56a2faffc60b5f2fe4520`, stripped as `$(cat)` |
| run shape | `taskset -c 3`, 1 thread [VM t1]; raw prompts, no ChatML, no BOS (`bos=none`, eos 151645) |

The old source pin `2d190d496` is retired: it was never the build the
fair benches used, and source builds died twice under VM load. Do not
reintroduce it. Verify tarball + model + text sha256 before trusting
any delta; do not redistribute the tarball.

## Procedure (llref, not llama-perplexity)

`llama-perplexity` cannot score our 316-token text: at b13368 it
refuses ("tokenizes to only 316 tokens", needs >= 2*n_ctx) and it
scores only the second half of each chunk, so there is no
"one chunk at -c 512 scores tokens[1..315]" mode. Use the raw-logit
scorer `archive/bench-llama-ref/llref.cpp` (PR #144): links the official
`libllama.so`, reads raw logits at every position (s164 teacher-forced
NLL over targets tokens[1..315], same scoring set as ours), greedy
argmax on raw logits (s165), raw first-step top-20 (s166).
n_ctx 1024, add_special=true / parse_special=false (this GGUF adds no
BOS; all prompt ids equal ours). Two configs: **default** (f16 KV,
flash-attn auto) and **KV f32 + no flash-attn** (`KVF32=1 NOFA=1`) —
the pair defines the noise floor for the gates below.

```bash
mkdir -p ~/workspace/tools/llama.cpp-prebuilt && cd ~/workspace/tools/llama.cpp-prebuilt
curl -fLO https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-x64.tar.gz
echo "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83  llama-b13368-bin-ubuntu-x64.tar.gz" | sha256sum -c
git ls-remote https://github.com/ggml-org/llama.cpp refs/tags/b13368   # expect 7b923e60af99…
tar xzf llama-b13368-bin-ubuntu-x64.tar.gz
git clone --depth 1 --branch b13368 https://github.com/ggml-org/llama.cpp ~/workspace/llama.cpp-b13368
L=~/workspace/tools/llama.cpp-prebuilt/llama-b13368 S=~/workspace/llama.cpp-b13368
g++ -O2 -std=c++17 -I$S/include -I$S/ggml/include archive/bench-llama-ref/llref.cpp \
  -L$L -lllama -lggml -lggml-base -Wl,-rpath,$L -o /tmp/llref
export LLAMA_LIBDIR=$L M=~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
printf '%s' "$(cat bench-perplexity/text.txt)" > /tmp/gettysburg-stripped.txt
PERTOK=1 taskset -c 3 /tmp/llref $M score /tmp/gettysburg-stripped.txt > archive/bench-llama-ref/out-vm/s164-default.txt
while IFS= read -r p; do taskset -c 3 /tmp/llref $M top20 "$p"; done < archive/bench-logits-diff/prompts.txt > archive/bench-llama-ref/out-vm/s166-default.txt
while IFS= read -r p; do taskset -c 3 /tmp/llref $M greedy 128 "$p"; done < archive/bench-llama-match/prompts.txt > archive/bench-llama-ref/out-vm/s165-default.txt
# repeat the three with KVF32=1 NOFA=1 into *-kvf32-nofa.txt, then:
python3 -I archive/bench-llama-ref/cmp.py
python3 -I archive/bench-llama-ref/cmp164.py bench-perplexity/result.txt archive/bench-llama-ref/out-vm/s164-default.txt
```

(llref prints its own `PROMPT:` line per prompt; do not echo another.)

## Results [VM t1], ours vs llama.cpp b13368 (zen4 backend)

s164 perplexity (316 tokens, 315 scored, ids identical):

| | ppl | mean_nll | top1 |
|---|---|---|---|
| ours (engine-v18-ppl) | 23.2243 | 3.145201 | 129/315 |
| llama default | 22.3630 | 3.107408 | 131/315 |
| llama KV f32, no FA | 23.9428 | 3.175666 | 125/315 |

Ours sits between the two llama configs. Per-token |Δnll| max 2.41
(default) / 2.84 (f32); top-1 agreement 281 / 280 of 315.

s165 greedy 128 (prompt ids 5/6/14 equal ours), common prefix:

| prompt | default | KV f32 |
|---|---|---|
| p0 capital of France | 128/128 | 26/128 |
| p1 water | 30/128 | 8/128 |
| p2 unicorns | 15/128 | 128/128 |

The two llama configs split from **each other** at 26 / 8 / 15 on the
same prompts — split position is backend/config noise at near-ties,
not an alignment signal by itself. (Cloud Xeon run split unicorns at
token 6 in both configs; the VM zen4 backend does not. Same model,
same ids — near-tie flips move with the backend.)

s166 first-step top-20 (shift-aligned): top-1 4/4 both configs, ids
equal, overlap 17–20/20, max|Δ| 0.21–0.90, mean|Δ| 0.07–0.29.
Llama-vs-llama (default vs KV f32) on the same prompts: overlap
17–20, max|Δ| 0.38–0.79, mean|Δ| 0.11–0.34.

## Gates (set from the measured llama-vs-llama spread, not guessed)

Noise floor on this model: llama.cpp's own f16-vs-f32 KV setting moves
ppl by **1.58** [VM t1] (1.33 [cloud Xeon t1]) and top-20 logits by up
to **0.79** max|Δ|. The old limits (|Δppl| > 0.5, logits ~1e-2,
greedy split < 10 = misalignment) are tighter than that floor and are
retired. Misalignment is now:

- s164: prompt/text ids differ, **or** ours outside the llama
  config spread by more than the spread itself (|Δppl| > ~1.6 from
  both configs). Inside [22.36, 23.94] = numerics.
- s165: prompt ids differ, **or** divergence at a position where
  llama's top-2 gap is large (> ~1.0). Split at a near-tie (gap
  ≲ 0.35, as measured) at any position, including < 10, = numerics.
- s166: prompt ids differ, top-1 mismatch, overlap < 17/20, or
  shift-aligned max|Δ| > 1.0 / mean|Δ| > 0.35. Below that = numerics.

All three pass on the VM rerun. Rows s164–s166: done.
