#!/bin/bash
# Correctness logs [VM t1] taskset -c ${CPU:-3}; same shapes as
# archive/engine-v15 check logs + Q3 think regression.
set -euo pipefail
HERE="$HOME/workspace/llm-rattle-tier0/engine-v17"
MODEL="$HOME/workspace/models/Qwen3-0.6B-Q4_K_M.gguf"
CPU="${CPU:-3}"
EXE="$HERE/engine_v17"
Q1="What is the capital of France?"
PP128=$(tr ' ' ',' < "$HERE/ids_pp128.txt")
TAIL13=$(cut -d' ' -f1-13 "$HERE/ids_q1.txt" | tr ' ' ',')
run() { echo "=== $1: taskset -c $CPU $EXE $MODEL ${*:2}"; shift; }
echo "loadavg_start=$(cat /proc/loadavg)"
taskset -c "$CPU" "$EXE" "$MODEL" --prompt "$Q1" --gen 32 > "$HERE/run_q1_text.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --prompt "$Q1" --gen 32 --prefill orig-drop > "$HERE/run_q1_origdefault.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --prompt "$Q1" --gen 32 --attn w --debug --chunk 128 > "$HERE/run_q1_wdebug_chunk128.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --prompt "$Q1" --gen 32 --prefill orig-drop --attn w --debug > "$HERE/run_q1_orig_wdebug.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --ids "$PP128" --gen 128 --attn w --debug --chunk 128 > "$HERE/run_pp128gen128_wdebug_chunk128.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --ids "$PP128" --gen 128 --prefill orig-drop --attn w --debug > "$HERE/run_pp128gen128_orig_wdebug.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --ids "$TAIL13" --gen 16 --attn w --debug --chunk 128 > "$HERE/run_tail13_wdebug.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --ids "$TAIL13" --gen 16 --prefill orig-drop --attn w --debug > "$HERE/run_tail13_orig_wdebug.txt" 2>&1
taskset -c "$CPU" "$EXE" "$MODEL" --prompt "What is the difference between JavaScript and TypeScript?" --think --gen 8 > "$HERE/run_q3_think_gen8.txt" 2>&1
echo "loadavg_end=$(cat /proc/loadavg)"
python3 "$HERE/check.py" | tee "$HERE/check.txt"
