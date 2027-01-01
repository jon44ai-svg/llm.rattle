#!/bin/sh
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -fno-math-errno bench.c -o bench -lm
taskset -c 0 ./bench
