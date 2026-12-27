#!/bin/bash
# Unproved build, Tier-0 pattern (see ../build.sh / q6k/q6k_ref.rt).
# Usage: build.sh [source.rt] [output-binary]
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
SRC="${1:-$HOME/workspace/llm-rattle-tier0/gguf-rattle/gguf_parse.rt}"
OUT="${2:-$HOME/workspace/llm-rattle-tier0/gguf-rattle/gguf_parse}"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name gguf_parse --output "$OUT" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  gguf_parse="$SRC,core,std"
