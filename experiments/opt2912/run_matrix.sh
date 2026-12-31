#!/bin/bash
# Очередь матрицы форм: ждёт конца A/B (pid $1), дальше память -> скорость -> точность градиента -> A/B качества.
# Каждая задача независима (сбой не останавливает очередь). Лог: /tmp/opt2912/matrix.log
cd ~/Develop/rwkv-metal/experiments/opt2912
P=../../.venv/bin/python
LOG=/tmp/opt2912/matrix.log
th() { swift -e 'import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)' 2>/dev/null; }
note() { echo "[$(date +%H:%M:%S) therm=$(th) swap=$(sysctl -n vm.swapusage | awk '{print $6}')] $*" >> $LOG; }
while kill -0 $1 2>/dev/null; do sleep 30; done
note "A/B закончен, остываю 180 с"; sleep 180
# L D V B lr
CONFIGS=("12 256 16384 16 1.5e-3" "12 256 65536 16 1.5e-3" "8 512 16384 16 1e-3" "8 512 65536 8 1e-3" "24 256 16384 8 1.5e-3" "12 768 65536 4 6e-4")
for c in "${CONFIGS[@]}"; do
  set -- $c
  for arm in "--tag base" "--tag new --bwd3 1 --cast_wkv 1"; do
    note "MEM L$1 D$2 V$3 B$4 $arm"
    ./run.sh --layers $1 --dim $2 --vocab $3 --batch $4 --steps 6 --warmup 2 $arm >> $LOG 2>&1 || note FAIL
  done
done
for c in "${CONFIGS[@]}"; do
  set -- $c
  note "остываю 90 с"; sleep 90
  note "SPEED L$1 D$2 V$3 B$4"
  $P speed_matrix.py --layers $1 --dim $2 --vocab $3 --batch $4 >> $LOG 2>&1 || note FAIL
done
for c in "${CONFIGS[@]}"; do
  set -- $c
  note "GRAD L$1 D$2 V$3 B$4"
  $P grad_precision.py --layers $1 --dim $2 --vocab $3 --batch $4 --lr $5 >> $LOG 2>&1 || note FAIL
done
note "AB 24x256 V16k B8"
$P ab_matrix.py --layers 24 --dim 256 --vocab 16384 --batch 8 --lr 1.5e-3 --out /tmp/opt2912/ab_24x256.jsonl > /tmp/opt2912/ab_24x256.log 2>&1 || note FAIL
note "AB 8x512 V65k B8"
$P ab_matrix.py --layers 8 --dim 512 --vocab 65536 --batch 8 --lr 1e-3 --out /tmp/opt2912/ab_8x512.jsonl > /tmp/opt2912/ab_8x512.log 2>&1 || note FAIL
note "ОЧЕРЕДЬ ГОТОВА"
