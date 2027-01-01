#!/data/data/com.termux/files/usr/bin/bash
# s853 Termux build script DRY-RUN by default. No phone claim:
# this validates prerequisites and prints the exact sequence.
# Real run needs Jon: DRY_RUN=0 bash termux_build.sh
set -u
DRY_RUN="${DRY_RUN:-1}"
fail() { echo "REJECT $1: $2"; exit 2; }
command -v clang >/dev/null 2>&1 || fail missing_clang "pkg install clang"
command -v python3 >/dev/null 2>&1 || fail missing_python3 "pkg install python"
[ -n "${HOME:-}" ] || fail missing_home "HOME unset (not Termux?)"
MODEL_DIR="${MODEL_DIR:-$HOME/qwen4-model}"
if [ "$DRY_RUN" != "1" ] && [ ! -d "$MODEL_DIR" ]; then
  fail missing_model_dir "$MODEL_DIR not present; model transfer is Jon-gated"
fi
echo "termux_build dry_run=$DRY_RUN model_dir=$MODEL_DIR"
echo "step1: clang -O3 -march=armv8.2-a+dotprod -o q8_dot q8_dot.c  # SDOT, no I8MM"
echo "step2: ./q8_dot --selftest  # oracle vectors from crates/q8-dot-proved"
echo "step3: shelf sizing for 12GB: resident 2.17GB + shelf ~4.3GB@8k (arm_spike.py)"
if [ "$DRY_RUN" = "1" ]; then echo "DRY-RUN ok: nothing built, nothing claimed"; exit 0; fi
fail not_implemented "real phone build is Jon-gated; spike only"
