#!/bin/bash
# s83 perplexity sanity [VM t1]: teacher-forced NLL of the fixed
# public-domain text (Gettysburg Address, 1863) via
# engine-v18-ppl --score. Raw text, no ChatML/system/BOS added
# beyond engine defaults; ids from the in-engine tokenizer.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE="${ENGINE:-$HERE/../archive/engine-v18-ppl/engine_v18ppl}"
MODEL="${MODEL:-$HOME/workspace/models/Qwen3-0.6B-Q4_K_M.gguf}"
sha256sum "$MODEL" "$HERE/text.txt"
taskset -c 3 "$ENGINE" "$MODEL" --raw \
  --prompt "$(cat "$HERE/text.txt")" --score \
  2>&1 | tee "$HERE/result.txt" | grep -E "^(prompt|ppl|timing) "
