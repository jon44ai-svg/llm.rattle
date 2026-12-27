#!/bin/bash
# Unproved build, Tier-0 pattern (copied from ../gguf-arena/build.sh,
# minus mapped/arena crates this slice does not need; same crate set
# as ../gguf-rattle/build.sh).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/dequant-real"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name dequant_real --output "$HERE/dequant_real" \
  --library-crates core,os,access,heap,global,alloc,std \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  dequant_real="$HERE/dequant_real.rt,core,std"
