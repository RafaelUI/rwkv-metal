#!/bin/bash
# run.sh <args...> -> строка RESULT + peak footprint из /usr/bin/time -l
cd ~/Develop/rwkv-metal
OUT=$(/usr/bin/time -l .venv/bin/python experiments/opt2912/bench.py "$@" 2>&1)
R=$(echo "$OUT" | grep '^RESULT' | sed 's/^RESULT //')
F=$(echo "$OUT" | grep -E "peak memory footprint" | awk '{printf "%.0f", $1/1048576}')
if [ -z "$R" ]; then echo "$OUT" | tail -5; else echo "$R" | sed "s/}\$/, \"footprint_MB\": $F}/"; fi
