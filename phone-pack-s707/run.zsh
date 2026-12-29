# s707 phone bench pack wrapper (Termux zsh).
#   zsh run.zsh          plan only (spawns nothing, writes nothing)
#   zsh run.zsh verify   hash-check pack files vs manifest
#   zsh run.zsh stage    stage pack to $OUT (idempotent)
# Execution of the bench steps themselves is Jon-gated device time;
# see pack.py plan. Paths in Termux home, NOT /sdcard (noexec).
# No /tmp, no shebang execution.
OUT="$HOME/s707-pack"
HERE="${0:A:h}"
case "${1:-plan}" in
  plan|verify) python3 "$HERE/pack.py" "$1" ;;
  stage)       python3 "$HERE/pack.py" stage --out "$OUT" ;;
  *) echo "usage: zsh run.zsh [plan|verify|stage]"; exit 2 ;;
esac
