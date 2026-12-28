#!/bin/bash
# bash build.sh        -> tests + bench (-O3)
# bash build.sh asan   -> ASan/UBSan tests
set -euo pipefail
cd "$(dirname "$0")"
CC=${CC:-cc}
if [ "${1:-}" = asan ]; then
  $CC -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all \
    -Wall -Wextra -ffp-contract=off -o test_vnni_prefill_asan \
    test_vnni_prefill.c vnni_prefill.c -lm
else
  $CC -O3 -Wall -Wextra -ffp-contract=off -o test_vnni_prefill \
    test_vnni_prefill.c vnni_prefill.c -lm
  $CC -O3 -Wall -Wextra -ffp-contract=off -o bench_vnni_prefill \
    bench_vnni_prefill.c vnni_prefill.c -lm
fi
