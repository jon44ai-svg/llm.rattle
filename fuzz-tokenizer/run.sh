#!/bin/bash
# s207: python fuzz roundtrip (real vocab) + Rattle encoder id diff +
# invalid-UTF-8 rejection. Model: ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf
# (sha256 pinned in fuzz_roundtrip.py). Exports go to a temp dir, not repo.
set -euo pipefail
cd "$(dirname "$0")/.."
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
python3 fuzz-tokenizer/fuzz_roundtrip.py --export "$TMP"
bash tokenizer/encode/build.sh "$PWD/tokenizer/encode/tokenizer_encode.rt" \
  "$TMP/tokenizer_encode" 2>/dev/null
"$TMP/tokenizer_encode" "$TMP/vocab.txt" "$TMP/merges.txt" "$TMP/texts.hex" \
  151644 151645 > "$TMP/rattle_out.txt"
python3 - "$TMP" << 'PY'
import json, sys
tmp = sys.argv[1]
expected = json.load(open(f"{tmp}/expected_ids.json"))
got = {}
for line in open(f"{tmp}/rattle_out.txt"):
    p = line.split()
    if len(p) >= 3 and p[0] == "enc":
        got[int(p[1])] = [] if p[2] == "ids=-" else \
            [int(x) for x in p[2][4:].split(",")]
bad = [i for i, e in enumerate(expected) if got.get(i) != e]
print(f"rattle-vs-python enc diff: {len(expected)} texts, "
      f"{len(bad)} mismatches")
assert not bad
PY
for hex in fffe c0af eda080 f4908080; do
  echo "$hex" > "$TMP/bad.hex"
  if "$TMP/tokenizer_encode" "$TMP/vocab.txt" "$TMP/merges.txt" \
       "$TMP/bad.hex" 151644 151645 >/dev/null 2>&1; then
    echo "FAIL: invalid UTF-8 $hex accepted"; exit 1
  fi
  echo "invalid UTF-8 $hex rejected (exit 1)"
done
echo "ALL PASS"
