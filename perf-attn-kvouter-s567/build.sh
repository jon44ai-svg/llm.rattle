#!/bin/bash
# s567 build: A ship + B kvouter (s464 source) -> /tmp/s567
set -euo pipefail
ROOT="${OPENRATTLE_ROOT:-$HOME/workspace/openrattle-01736db1/rattle}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${OUT:-/tmp/s567}"
mkdir -p "$OUT"
cd "$ROOT"
for spec in "engine_ship:$HERE/../engine-v19-kvauto/engine.rt" \
            "engine_kvouter:$HERE/../perf-attn-slab-s464/engine_kvouter.rt"; do
  name="${spec%%:*}"; src="${spec#*:}"
  build/rattle build --unproved -O3 --threads 2 \
    --crate-name "$name" --output "$OUT/$name" \
    --library-crates core,os,access,heap,global,alloc,std,mapped \
    core=library/core/src/lib.rt \
    os=library/os/src/lib.rt,core \
    access=library/access/src/lib.rt,core,os \
    heap=library/heap/src/lib.rt,core,access,os \
    global=library/global/src/lib.rt,core \
    alloc=library/alloc/src/lib.rt,core,global \
    std=library/std/src/lib.rt,core,access,alloc,global,heap,os \
    mapped=library/mapped/src/lib.rt,core \
    "$name=$src,core,std,mapped" 2>&1 | tee -a "$HERE/build.log"
done
ls -l "$OUT"; sha256sum "$OUT"/engine_ship "$OUT"/engine_kvouter
