#!/bin/bash
# engine-v20-prefilldiet candidate build (s416 foreign-C decode).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/build.py" 2>&1 | tee "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "${OUT:-/tmp/prefill-diet}/engine_prefilldiet"
