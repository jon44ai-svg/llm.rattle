#!/bin/bash
# s416 bench-actions candidate slot: build engine-v20-prefilldiet
# (foreign decode+prefill TUs) to $CANDIDATE_OUT.
# Env from bench.yml: CANDIDATE_OUT, CANDIDATE_DIR, RATTLE_ROOT.
set -euo pipefail
HERE="${CANDIDATE_DIR:-$(cd "$(dirname "$0")" && pwd)}"
OUT_DIR="$(mktemp -d)"
OPENRATTLE_ROOT="${RATTLE_ROOT:?}" OUT="$OUT_DIR" \
  python3 "$HERE/build.py"
mkdir -p "$(dirname "${CANDIDATE_OUT:?}")"
cp "$OUT_DIR/engine_prefilldiet" "$CANDIDATE_OUT"
chmod +x "$CANDIDATE_OUT"
