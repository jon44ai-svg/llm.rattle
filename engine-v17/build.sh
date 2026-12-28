#!/bin/bash
# Unproved build (same compiler path as ../archive/engine-v15/build.sh).
# Tees full compiler output to build.log: gate is ZERO
# `simplify` refusal notes (check.py greps; especially
# attn_decode_pair / attn_decode_simd / generatable).
set -euo pipefail
ROOT="$HOME/workspace/openrattle-01736db1/rattle"
HERE="$HOME/workspace/llm-rattle-tier0/engine-v17"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name engine_v17 --output "$HERE/engine_v17" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  engine_v17="$HERE/engine.rt,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
echo "build rc=${PIPESTATUS[0]}" | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes in build.log"
