#!/bin/bash
# s865 PLD candidate build (s678 = s675 prefilldiet + s674 decodeglue).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/build.py" 2>&1 | tee "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "${OUT:-/tmp/pld-s865}/engine_pld"
