#!/bin/bash
# kernels-qwen4 (s724): build bench + probe, -ffp-contract=off.
set -e
cd "$(dirname "$0")"
gcc -O2 -ffp-contract=off -Wall -Wextra -o bench bench.c kq4.c -lm
gcc -O2 -ffp-contract=off -Wall -Wextra -o probe probe.c kq4.c -lm
echo "built bench probe"
