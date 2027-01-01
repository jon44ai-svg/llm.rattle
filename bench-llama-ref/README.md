# s164 / s165 / s166 vs official llama.cpp b13368 [cloud Xeon t1]

Run 2026-12-27 by claude. llama.cpp side only; ours is the committed
[VM t1] output in `bench-perplexity/`, `bench-llama-match/`,
`bench-logits-diff/` (not re-run).

## Build used (official, verified)

| item | value |
|---|---|
| release | ggml-org/llama.cpp `b13368`, asset `llama-b13368-bin-ubuntu-x64.tar.gz` (24,501,903 B) |
| tarball sha256 | `20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83` (= value recorded in `docs/OVERNIGHT-2026-12-26.md`) |
| tag commit | `7b923e60af99239b876f33c192b736623ab573cf` (`git ls-remote`); binaries report `build 13368, commit 7b923e60a` |
| headers for `llref` | `include/llama.h`, `ggml/include/*.h` from the same tag (shallow clone) |
| CPU backend loaded here | `libggml-cpu-sapphirerapids.so` (Intel Xeon @ 2.10GHz, AVX-512) |
| model | `Qwen3-0.6B-Q4_K_M.gguf` sha256 `ac2d9771…524a` (llm.rattle release `rattle-compiler-qwen3-2026-12-27`) |
| text | `bench-perplexity/text.txt` sha256 `9e3902db…4520`, stripped as `$(cat)` |

Not the `2d190d496` source pin in `docs/LLAMA-RESTORE.md`: this is the
prebuilt release the fair benches used. Machine is NOT the VM, so
labels are [cloud Xeon t1]; ours is [VM t1].

## Why a small tool (`llref.cpp`) instead of llama-perplexity

`llama-perplexity` at b13368 refuses the text: "tokenizes to only 316
tokens" (needs >= 2*n_ctx), and it scores only the second half of each
chunk, so the pack's "one chunk at -c 512 scores tokens[1..315]" does
not hold. `llref` links the official `libllama.so` and reads raw
logits for every position (same scoring set as ours), greedy argmax on
raw logits (s165), and raw first-step top-20 (s166). 1 thread,
`taskset -c 3`, n_ctx 1024, add_special=true / parse_special=false
(this GGUF adds no BOS; all prompt ids equal ours).

Two llama.cpp configs: **default** (f16 KV, flash-attn auto) and
**KV f32 + no flash-attn** (env `KVF32=1 NOFA=1`).

## Results

s164 perplexity (316 tokens, 315 scored, ids identical to ours):

| | ppl | mean_nll | top1 | Δppl vs ours 23.2243 |
|---|---|---|---|---|
| llama default | 22.3190 | 3.105440 | 124/315 | −0.905 |
| llama KV f32, no FA | 23.6471 | 3.163243 | 127/315 | +0.423 |

pos0 target nll 16.6585 vs ours 16.6555. Per-token |Δnll| up to 2.8
(default) / 2.5 (f32); top-1 agreement 273 / 281 of 315.

s165 greedy 128 (prompt ids 5/6/14 equal ours):

| prompt | default: common prefix | KV f32: common prefix |
|---|---|---|
| p0 capital of France | 128/128 | 128/128 |
| p1 water | 30/128 | 9/128 |
| p2 unicorns | 6/128 | 6/128 |

Every divergence is a near-tie in llama's own logits at our prefix:
p1@30 top-2 gap 0.117 (ours took #2), p1@9 the two llama configs
disagree with each other (gap 0.33 / 0.11), p2@6 top-3 within 0.13.

s166 first-step top-20 (shift-aligned on the common set):

| prompt | top1 | overlap | max|Δ| default / f32 | mean|Δ| default / f32 |
|---|---|---|---|---|
| France | 12095 = | 19 / 19 | 0.454 / 0.465 | 0.152 / 0.171 |
| water | 23552 = | 19 / 19 | 0.353 / 0.477 | 0.131 / 0.189 |
| fibonacci | 198 = | 19 / 20 | 0.266 / 0.127 | 0.080 / 0.052 |
| Gettysburg | 6144 = | 19 / 19 | 0.537 / 0.840 | 0.245 / 0.291 |

Noise floor: llama default vs llama KV-f32 on the same prompts gives
max|Δ| 0.31–0.70, mean 0.11–0.20, and moves ppl by 1.33.

## Verdict

Numerics-only, no misalignment found: tokenization identical on all 8
prompts/texts, top-1 4/4, ours sits inside the spread between two
llama.cpp configs, greedy splits only at near-ties. The gates in
`docs/LLAMA-RESTORE.md` (|Δppl| < 0.5, logits ~1e-2) are tighter than
llama.cpp's own f16-vs-f32 KV difference on this 0.6B Q4_K_M model.
Open: whether to retune those gates, and a same-machine rerun of ours
(cross-machine here: ours [VM t1], llama [cloud Xeon t1]).

## Reproduce (any x86-64 Linux)

```bash
mkdir -p ~/workspace/tools/llama.cpp-prebuilt && cd ~/workspace/tools/llama.cpp-prebuilt
curl -fLO https://github.com/ggml-org/llama.cpp/releases/download/b13368/llama-b13368-bin-ubuntu-x64.tar.gz
echo "20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83  llama-b13368-bin-ubuntu-x64.tar.gz" | sha256sum -c
git ls-remote https://github.com/ggml-org/llama.cpp refs/tags/b13368   # expect 7b923e60af99…
tar xzf llama-b13368-bin-ubuntu-x64.tar.gz && ./llama-b13368/llama-cli --version   # build 13368, commit 7b923e60a
git clone --depth 1 --branch b13368 https://github.com/ggml-org/llama.cpp ~/workspace/llama.cpp-b13368   # headers only
L=~/workspace/tools/llama.cpp-prebuilt/llama-b13368 S=~/workspace/llama.cpp-b13368
g++ -O2 -std=c++17 -I$S/include -I$S/ggml/include bench-llama-ref/llref.cpp \
  -L$L -lllama -lggml -lggml-base -Wl,-rpath,$L -o /tmp/llref
export LLAMA_LIBDIR=$L M=~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
printf '%s' "$(cat bench-perplexity/text.txt)" > /tmp/gettysburg-stripped.txt
PERTOK=1 taskset -c 3 /tmp/llref $M score /tmp/gettysburg-stripped.txt > bench-llama-ref/out/s164-default.txt
while IFS= read -r p; do taskset -c 3 /tmp/llref $M top20 "$p"; done < bench-logits-diff/prompts.txt > bench-llama-ref/out/s166-default.txt
while IFS= read -r p; do taskset -c 3 /tmp/llref $M greedy 128 "$p"; done < bench-llama-match/prompts.txt > bench-llama-ref/out/s165-default.txt
# repeat the three with KVF32=1 NOFA=1 into *-kvf32-nofa.txt, then:
python3 -I bench-llama-ref/cmp.py
python3 -I bench-llama-ref/cmp164.py bench-perplexity/result.txt bench-llama-ref/out/s164-default.txt
```
Label results [VM t1] on the VM. Do not redistribute the tarball.
