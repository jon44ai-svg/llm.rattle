#!/bin/bash
# s779 candidate build: transform + residue build.py shape.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/transform.py" 2>&1 | tee "$HERE/build.log"
python3 "$HERE/build.py" 2>&1 | tee -a "$HERE/build.log"
ls -l "${OUT:-$HOME/.llm-rattle-build/s779}/engine_s779"
