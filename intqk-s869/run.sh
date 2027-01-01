#!/bin/sh
# s869 spike bench [VM EPYC-9D25 t1]: build + paired AB/BA ctx2048.
# Core 0 was the quiet core during the recorded run (siblings on 1-3);
# override with CORE=n. Ratios are paired medians, loadavg per round
# in results.txt.
set -e
cd "$(dirname "$0")"
gcc -O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -mavxvnni \
    -mavx512vnni -mfma -mf16c -Wall -o /tmp/s869-bench bench.c -lm
taskset -c "${CORE:-0}" /tmp/s869-bench
