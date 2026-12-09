#!/bin/bash
# usage: bench_mlx_upgrade.sh <venv> <args...>  -> печатает RESULT и peak footprint
VENV=$1; shift
cd ~/Develop/rwkv-metal
OUT=$(/usr/bin/time -l $VENV/bin/python experiments/bench_mlx_upgrade.py "$@" 2>&1)
echo "$OUT" | grep RESULT | tr -d '\n'
echo "$OUT" | grep -E "peak memory footprint" | awk '{printf " peak_MB=%.0f\n", $1/1048576}'
echo "$OUT" | grep -E "Error|Traceback" | head -3
