#!/bin/bash
# s743: fetch vendored OpenRattle compiler + library (upstream
# openrattleorg/rattle wiped empty 2027-01-01; see
# docs/OPENRATTLE-VENDOR-S743.md). All assets sha256-pinned on
# llm.rattle releases; no upstream fetch anywhere.
#
# Usage: fetch_openrattle.sh <commit-or-prefix> <dest> [library|proved]
#   dest is the openrattle dir: library mode creates
#   dest/rattle/library/<crate>/src + dest/rattle/build/rattle;
#   proved mode (f7dca19 only) also creates dest/antt + the Bazel
#   workspace under dest/rattle. A pre-existing dest/rattle/build/
#   rattle with the pinned sha256 (CI cache restore) skips the
#   47 MB compiler zip download.
set -euo pipefail

COMMIT="${1:?commit}"; DEST="${2:?dest}"; MODE="${3:-library}"
VENDOR="https://github.com/jon44ai-svg/llm.rattle/releases/download/openrattle-vendor-2027-01-01"
OLD="https://github.com/jon44ai-svg/llm.rattle/releases/download/rattle-compiler-qwen3-2026-12-27"

case "$COMMIT" in
  01736db1*)
    LIB_TAR="openrattle-01736db1-library.tar.gz"
    LIB_SHA="54371822bd9ad2f935024da1acfa5ce3764126e326289a8f4ea2f21a02ea4131"
    ZIP_URL="$OLD/rattle-01736db1.zip"
    ZIP_SHA="35d46ee28d5b50cce5ce7da4093710fa90a73f38b44efecd3ecfe10b1718f6c4"
    BIN_SHA="42eebc1404734ae66549a4876db684bc986e8d9477edba310efeea11983106bf"
    ;;
  f7dca19*)
    LIB_TAR="openrattle-f7dca19-library.tar.gz"
    LIB_SHA="414b0af6fd45c9389109f3b0d5e679c486eecb28ee451c14a554678d8b9610b5"
    PROVED_TAR="openrattle-f7dca19-proved.tar.gz"
    PROVED_SHA="50a45e173733ebf8bcbc1b6bad59516ff15eb258c41b3b0ec271df403a43a27a"
    ZIP_URL="$VENDOR/rattle-f7dca19.zip"
    ZIP_SHA="0c3edb1f5ad166ee91f61259c4a0402b739f9278fe1e67f439f23f16e677f089"
    BIN_SHA="680a05129b9535e0a71407317dc286086079c952e94710550fd55dba609840d5"
    ;;
  *) echo "::error::unknown OpenRattle pin $COMMIT (vendored: 01736db1, f7dca19)"; exit 1 ;;
esac

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
fetch() { # url sha dest
  curl -fsSL --retry 3 -o "$3" "$1"
  echo "$2  $3" | sha256sum -c - >/dev/null
  echo "vendored ok: $(basename "$3") sha256 verified"
}

mkdir -p "$DEST/rattle/build"
if [ "$MODE" = "proved" ]; then
  [ -n "${PROVED_TAR:-}" ] || { echo "::error::proved mode only vendored for f7dca19"; exit 1; }
  fetch "$VENDOR/$PROVED_TAR" "$PROVED_SHA" "$TMP/$PROVED_TAR"
  # Tarball root is openrattle/ (rattle/ + antt/ siblings).
  tar -xzf "$TMP/$PROVED_TAR" -C "$(dirname "$DEST")"
else
  fetch "$VENDOR/$LIB_TAR" "$LIB_SHA" "$TMP/$LIB_TAR"
  tar -xzf "$TMP/$LIB_TAR" -C "$DEST"
fi

BIN="$DEST/rattle/build/rattle"
if [ -f "$BIN" ] && echo "$BIN_SHA  $BIN" | sha256sum -c - >/dev/null 2>&1; then
  echo "vendored ok: compiler binary already present (cache), sha256 verified"
else
  fetch "$ZIP_URL" "$ZIP_SHA" "$TMP/compiler.zip"
  python3 - "$TMP/compiler.zip" "$DEST/rattle/build" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
assert z.namelist() == ["rattle"], z.namelist()
z.extract("rattle", sys.argv[2])
PY
  echo "$BIN_SHA  $BIN" | sha256sum -c - >/dev/null
  echo "vendored ok: compiler binary sha256 verified"
fi
chmod +x "$BIN"
test -f "$DEST/rattle/library/core/src/lib.rt"
echo "openrattle vendored: pin=$COMMIT mode=$MODE dest=$DEST"
