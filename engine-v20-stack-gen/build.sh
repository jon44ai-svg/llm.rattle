#!/bin/bash
# engine-v20-stack-gen (s731 = stack + host-generation
# B-tile dispatch Zen4/Zen5 only) candidate build.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/build.py" 2>&1 | tee "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "${OUT:-/tmp/stack-gen-s731}/engine_stack_gen"
