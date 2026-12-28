#!/bin/bash
# s685: transform + build both dump binaries [VM t1].
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 "$HERE/transform.py"
OUT=/tmp/kl-s685/out-v20 python3 /tmp/kl-s685/v20/build.py > "$HERE/build-v20.log" 2>&1
OUT=/tmp/kl-s685/out-residue python3 /tmp/kl-s685/residue/build.py > "$HERE/build-residue.log" 2>&1
grep -c simplify "$HERE/build-v20.log" "$HERE/build-residue.log" || true
ls -l /tmp/kl-s685/out-v20/engine_v20vnni /tmp/kl-s685/out-residue/engine_residue
