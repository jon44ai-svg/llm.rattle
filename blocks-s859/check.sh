#!/bin/bash
# s859 synthetic cols16640 gates (ffp-contract=off: oracle must
# not FMA-contract the Q4 epilogue the TU computes unfused).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cc -O2 -ffp-contract=off -Wall -o /tmp/test_blocks_s859 \
  "$HERE/test_blocks.c" "$HERE/../engine-v20-residue/vnni_decode.c" -lm
/tmp/test_blocks_s859
RATTLE_R4=1 /tmp/test_blocks_s859
RATTLE_VNNI_TIER=ymm /tmp/test_blocks_s859
