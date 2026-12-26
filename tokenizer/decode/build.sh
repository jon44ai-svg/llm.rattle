#!/bin/bash
# Unproved build, Tier-0 pattern (see ../gguf-rattle/build.sh).
# Usage: build.sh [source.rt] [output-binary]
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
SRC="${1:-$HOME/workspace/llm-rattle-tier0/tokenizer-rattle/tokenizer_decode.rt}"
OUT="${2:-$HOME/workspace/llm-rattle-tier0/tokenizer-rattle/tokenizer_decode}"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name tokenizer_decode --output "$OUT" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  tokenizer_decode="$SRC,core,std"
