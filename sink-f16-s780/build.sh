#!/bin/bash
# s780 spike build: transform residue engine + residue build recipe.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
python3 "$HERE/build.py" 2>&1 | tee -a "$HERE/build.log"
grep -n "simplify" "$HERE/build.log" || echo "no simplify notes"
ls -l "${OUT:-$HOME/.llm-rattle-build/s780}/engine_s780"
