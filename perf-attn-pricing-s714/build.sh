#!/bin/bash
# s714 attn phase micro build -> /tmp/s714 (pinned compiler, s464 form)
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s714}"
mkdir -p "$OUT"
python3 "$HERE/gen_micro.py" 2>&1 | tee "$HERE/build.log"
cd "$ROOT"
build/rattle build --unproved -O3 --threads 2 \
  --crate-name attn_phase_micro --output "$OUT/attn_phase_micro" \
  --library-crates core,os,access,heap,global,alloc,std,mapped \
  core=library/core/src/lib.rt \
  os=library/os/src/lib.rt,core \
  access=library/access/src/lib.rt,core,os \
  heap=library/heap/src/lib.rt,core,access,os \
  global=library/global/src/lib.rt,core \
  alloc=library/alloc/src/lib.rt,core,global \
  std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
  mapped=library/mapped/src/lib.rt,core \
  "attn_phase_micro=$HERE/attn_phase_micro.rt,core,std,mapped" \
  2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "$OUT/attn_phase_micro"; sha256sum "$OUT/attn_phase_micro"
