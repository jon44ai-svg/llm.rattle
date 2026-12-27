#!/bin/bash
# Build + run the Rattle softmax property harness (unproved build;
# exercises the real Rattle core f32 exp). Compiler: pinned Open
# Rattle checkout (see notebooks/ params / CLAUDE.md).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="${RATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name softmax_check --output "$HERE/softmax_check" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  softmax_check="$HERE/softmax_check.rt,core,std,mapped"
"$HERE/softmax_check" | tee "$HERE/run.txt"
