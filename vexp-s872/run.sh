#!/bin/sh
# s872 spike bench [VM EPYC-9D25 t1]: build + paired AB/BA ctx2048.
set -e
cd "$(dirname "$0")"
gcc -O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavxvnni \
    -mavx512vnni -mfma -mf16c -Wall -o /tmp/s872-bench bench.c -lm
taskset -c "${CORE:-0}" /tmp/s872-bench
