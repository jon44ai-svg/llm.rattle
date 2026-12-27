# s164 — perplexity vs llama.cpp: BLOCKED on binary, procedure ready

Status 2026-12-27: **no llama-perplexity (or llama-cli/llama-bench)
binary and no llama.cpp source on this VM.** `which` finds none;
`~/workspace/llama.cpp` (commit `2d190d496`, where perf-threads built
`llama-bench` only — see `../perf-threads/README.md`,
`llama-cmake.log`) no longer exists. Per task constraint, no large
download was made to replace it, so the ggml delta is **not measured
yet**. Everything below is the exact run to execute once the pinned
source is back; expected outcome and alignment pitfalls are analysed
so the comparison is apples-to-apples on first try.

## Reference (ours, already measured)

`result.txt` / `run.sh` (s83): Gettysburg `text.txt` sha256
`9e3902db…4520`, model Qwen3-0.6B-Q4_K_M.gguf sha256 `ac2d9771…524a`,
engine-v18-ppl `--raw --score` [VM t1]:

```
ppl tokens_scored=315 mean_nll=3.145201 ppl=23.2243 top1=129/315
```

316 prompt tokens, targets = tokens[1..315], each scored with full
left context (pos0 target nll 16.655453 from 1-token context).

## Tokenization alignment analysis

1. **BOS: none on either side.** Engine config line: `bos=none`.
   GGUF carries `tokenizer.ggml.add_bos_token` metadata and this
   Qwen3 adds no BOS (eos=151645 `<|im_end|>`, endoftext=151643). llama-perplexity
   tokenizes with special-token addition enabled, which for this GGUF
   adds nothing. Verify in its log: token count must be **316**.
2. **ChatML: none on either side.** Ours is `--raw` (no
   `<|im_start|>` system/user wrapping, despite the GGUF carrying a
   4905-char `tokenizer.chat_template`). llama-perplexity reads the
   file raw and never applies the chat template. Do **not** use
   llama-cli chat mode for this comparison.
3. **Trailing newline — the one real trap.** `run.sh` passes
   `--prompt "$(cat text.txt)"`; shell command substitution strips
   trailing newlines, so our 316 tokens end `…9393,13` ("earth.")
   with no final `\n` token. `llama-perplexity -f text.txt` reads the
   file verbatim and will tokenize the trailing `\n` (1474 bytes) as
   an extra token (id 198), scoring 316 targets instead of 315 and
   shifting ppl slightly. Fix: feed it a stripped copy (below), or
   accept and note the one-token difference. Stripped copy is exact.
4. **Chunking/stride.** Default llama-perplexity splits into
   ctx-sized chunks and does not score the first token of a chunk;
   with `--ppl-stride 0` (default) there is no sliding window. 316
   tokens fit one chunk at `-c 512`, so targets = tokens[1..315]
   with full left context — identical scoring set to ours, including
   the cold pos0→1 prediction. Do not raise chunks/stride.
5. **Numerics.** Same GGUF weights; differences are kernel arithmetic
   order/precision (ggml f32 accumulations vs our dequant path).
   Expect |Δppl| small (order 0.01–0.1); a delta >0.5 or token count
   ≠316 means misalignment (BOS/newline/template), not a model diff.
   Also compare mean_nll = ln(ppl): ours 3.145201.

## Exact reproducible procedure [VM t1]

```bash
# 1. restore pinned source (the perf-threads baseline commit)
git clone https://github.com/ggml-org/llama.cpp ~/workspace/llama.cpp
cd ~/workspace/llama.cpp && git checkout 2d190d496
# 2. build only the perplexity tool (same flags family as perf-threads)
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release
cmake --build build-perf --target llama-perplexity -j4
# 3. stripped-text copy (match shell $(cat) semantics) + hash check
cd ~/workspace/llm.rattle/bench-perplexity
printf '%s' "$(cat text.txt)" > /tmp/gettysburg-stripped.txt
sha256sum ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf text.txt
#    expect ac2d9771…524a and 9e3902db…4520
# 4. run, single thread pinned like run.sh [VM t1]
taskset -c 3 ~/workspace/llama.cpp/build-perf/bin/llama-perplexity \
  -m ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  -f /tmp/gettysburg-stripped.txt -c 512 -t 1 --chunks 1 \
  2>&1 | tee llama-result.txt
```

Acceptance gates before quoting a delta: log shows 316 tokens /
1 chunk; final line `Final estimate: PPL = <x>`; record
Δ = x − 23.2243 and ln(x) − 3.145201, labelled [VM t1], with the
llama.cpp commit. If token count is 317, the newline trap (point 3)
was not applied; if ≫316, a template/BOS crept in.

## Blocker

Only the missing llama.cpp tree/binary. No model, text, or method
blocker: model + text hashes verified on VM 2026-12-27, alignment
fully determined above. Whoever restores `~/workspace/llama.cpp`
(or authorises the ~tens-of-MB clone) can produce the delta in
~5 min build + seconds of scoring [VM t1].
