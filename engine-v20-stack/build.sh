#!/bin/bash
# engine-v20-stack (s701 = s697 B-tile + s709 diet2) candidate build (s696 = residue + TU tile cap).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/build.py" 2>&1 | tee "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "${OUT:-/tmp/stack-s701}/engine_stack"
