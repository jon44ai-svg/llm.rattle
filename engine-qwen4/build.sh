#!/bin/bash
# Unproved build (engine-synth pattern). Threads <= 2 (VM RAM tight).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-qwen4-trunk/engine-qwen4"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_qwen4 --output "$HERE/engine_qwen4" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_qwen4="$HERE/engine_qwen4.rt,core,std,mapped"
