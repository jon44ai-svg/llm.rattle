#!/bin/bash
# Unproved build, Tier-0 pattern (see ../gguf-rattle/build.sh).
# Adds mapped + arena crates (both need only core).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/gguf-arena"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name probe --output "$HERE/probe" \
  --library-crates core,os,access,heap,global,alloc,std,mapped,arena \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  arena=library/arena/src/lib.rt,core \
  probe="$HERE/probe.rt,core,std,mapped,arena"
