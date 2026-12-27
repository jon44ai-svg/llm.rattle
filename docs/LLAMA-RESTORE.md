# llama.cpp restore pack — unblocks s164 / s165 / s166

Status 2026-12-27 (s210): **not restored.** No llama.cpp source or
`llama-*` binary on this VM (`~/workspace/llama.cpp` absent, `which`
empty for perplexity/cli/completion/server); this pack deliberately
performs **no download**. It consolidates the three blocked
comparisons into one pinned restore + build + gated run sequence, so
whoever is authorised to clone (~tens of MB) can execute all three
without re-deriving alignment. Per-task detail stays authoritative:
`bench-perplexity/LLAMA-COMPARE.md` (s164),
`bench-llama-match/README.md` (s165),
`bench-logits-diff/README.md` (s166). Our side of all three is
already measured and committed [VM t1]; nothing below re-runs ours.

## Pins (verify before trusting any delta)

| item | pin |
|---|---|
| llama.cpp commit | `2d190d496` (perf-threads baseline; short hash as recorded in-tree — record the full `git rev-parse HEAD` after checkout) |
| model | `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf` sha256 `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a` |
| s164 text | `bench-perplexity/text.txt` sha256 `9e3902db6c85b822bf9929758428036395ad4ea680f56a2faffc60b5f2fe4520` |
| build flags | `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF` (perf-threads `llama-cmake.log` family) |
| run shape | `taskset -c 3 … -t 1` [VM t1] everywhere; raw prompts, no ChatML, no BOS (this GGUF: `bos=none`, eos 151645) |

Model + text hashes re-verified on VM 2026-12-27 for this pack.

## 1. Restore + build (once, ~5 min under load)

```bash
git clone https://github.com/ggml-org/llama.cpp ~/workspace/llama.cpp
cd ~/workspace/llama.cpp && git checkout 2d190d496
git rev-parse HEAD            # record full hash in every result
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
cmake --build build-perf -j4 \
  --target llama-perplexity llama-completion llama-server
ls build-perf/bin/            # confirm target names at this rev
```

If a target name differs at `2d190d496` (e.g. `llama-cli` instead of
`llama-completion`), use the listed name and note it — do not
silently switch commits. `llama-server` needs no curl here
(`-DLLAMA_CURL=OFF` only drops model-download support).

Pre-flight gates, all must pass before any comparison run:

```bash
sha256sum ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
          ~/workspace/llm.rattle/bench-perplexity/text.txt
# expect the two hashes in the pin table
cd ~/workspace/llama.cpp && git status --porcelain   # clean tree
```

## 2. s164 — perplexity delta

Ours [VM t1]: 316 tokens, 315 scored, `mean_nll=3.145201`,
`ppl=23.2243`, top1 129/315 (`bench-perplexity/result.txt`).

```bash
cd ~/workspace/llm.rattle/bench-perplexity
printf '%s' "$(cat text.txt)" > /tmp/gettysburg-stripped.txt
taskset -c 3 ~/workspace/llama.cpp/build-perf/bin/llama-perplexity \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  -f /tmp/gettysburg-stripped.txt -c 512 -t 1 --chunks 1 \
  2>&1 | tee llama-result.txt
```

Gates: log shows **316 tokens / 1 chunk** (317 = trailing-newline
token 198 leaked, stripped copy not used; ≫316 = BOS/template).
Record `Δppl = PPL − 23.2243` and `Δnll = ln(PPL) − 3.145201`
[VM t1] with the full commit. Expect |Δppl| ~0.01–0.1 (kernel
accumulation order); >0.5 is misalignment, not a model difference.

## 3. s165 — greedy 128-token match

Ours [VM t1]: 3 raw prompts, prompt-id counts **5 / 6 / 14**, all
128 gen, no EOS hit, gen_sha `8e28786c020d` / `c766454f0178` /
`f708b9b5fc16` (`bench-llama-match/ours.json` — compare id lists,
sha is only a fingerprint).

```bash
cd ~/workspace/llm.rattle/bench-llama-match
while IFS= read -r p; do
  taskset -c 3 ~/workspace/llama.cpp/build-perf/bin/llama-completion \
    -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
    -p "$p" -n 128 --temp 0 --top-k 0 -t 1 --no-display-prompt
done < prompts.txt
```

Gates: prompt token counts equal 5/6/14 before comparing; compare
generated **ids** (token-id/logprob dump if detokenized whitespace
differs); report per-prompt longest common prefix / 128 + first
divergence. Exact or near-exact expected; divergence <10 tokens =
alignment error (BOS/template/trailing space), late divergence =
check the top-2 logit gap there via s166 before calling it a bug.
EOS: ours includes the stop token in `gen_ids`; compare prefix up
to stop. `--ignore-eos` only as a separately labelled variant.

## 4. s166 — first-step top-20 logits

Ours [VM t1]: raw unmasked top-20 @6dp, 4 prompts, top1
12095 / 23552 / 198 / 6144 with gaps 3.078 / 5.818 / 2.529 /
4.188 (`bench-logits-diff/ours.txt`).

```bash
taskset -c 3 ~/workspace/llama.cpp/build-perf/bin/llama-server \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf -c 512 -t 1 &
# per prompt in bench-logits-diff/prompts.txt, byte-exact, e.g.:
curl -s localhost:8080/completion -d '{
  "prompt": "The capital of France is", "n_predict": 1,
  "n_probs": 20, "temperature": 0, "cache_prompt": false}'
# stop the server when done
```

`completion_probabilities[0].top_logprobs` is **logprobs, not
logits** — compare gaps/rank/overlap directly, or mean-shift-align
before |Δ|; never subtract logprobs from logits. (`llama-eval-callback`
for raw logits only if present at the pinned rev; verify `--help`.)
Gates: llama prompt ids exactly match `ours.txt` per prompt;
top-1 matches on all 4; then top-20 set overlap + max/mean |Δ|
after shift alignment [VM t1]. Expect ~1e-2 scale; top-1 mismatch
or |Δ| ≫ 0.1 = misalignment (ChatML/BOS/trailing space/masked-vs-raw).

## 5. Recording template (fill per task, commit beside ours)

```
llama.cpp <full-hash> (pin 2d190d496), build-perf Release/NATIVE/CURL=OFF
model sha256 ac2d9771…524a, [VM t1] taskset -c 3
s164: tokens=316 chunks=1 PPL=<x> Δppl=<x−23.2243> Δnll=<ln x−3.145201>
s165: prompt counts 5/6/14, common prefix <a>/128 <b>/128 <c>/128, first div <pos|none>
s166: top1 4/4 <y/n>, overlap <n>/20 per prompt, max|Δ|=<x> mean|Δ|=<y> (shift-aligned)
verdict per task: match / numerics-only / misalignment-found (describe)
```

On completion: s164–s166 move blocked → done with these numbers;
update `bench-perplexity/LLAMA-COMPARE.md` status line and the
findings index. Keep `~/workspace/llama.cpp` (pinned, clean) so the
next comparison does not re-block; deleting it re-creates this pack's
reason to exist.
