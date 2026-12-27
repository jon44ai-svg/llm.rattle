#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v2 -ffp-contract=off -Wall -Wextra -o bench bench.c vnni_decode.c -lm
echo built ./bench
