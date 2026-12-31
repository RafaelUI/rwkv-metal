#!/bin/bash
# все сценарии real_ab.py на двух плечах (WKV_V3=1/0), порядок плеч чередуется; память -- /usr/bin/time -l
cd ~/Develop/rwkv-metal
OUT=${1:-/tmp/opt2912/real/real_ab.jsonl}
i=0
for S in lora04 qlora15 lora04_ckpt state15 qlora04_q4 top04 long04 pack04; do
  if [ $((i % 2)) -eq 0 ]; then ARMS="1 0"; else ARMS="0 1"; fi
  for v in $ARMS; do
    echo "=== $S WKV_V3=$v $(date +%H:%M:%S)"
    WKV_V3=$v /usr/bin/time -l .venv/bin/python experiments/opt2912/real_ab.py $S --out $OUT 2>&1 \
      | grep -E "REAL|Error|Traceback|peak memory footprint|File \"" | cut -c1-700
  done
  i=$((i+1))
done
echo REAL_DONE
