#!/bin/bash
# engine-v20-decodeglue candidate build (s674 decode glue).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/build.py" 2>&1 | tee "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "${OUT:-/tmp/decodeglue}/engine_v20vnni"
