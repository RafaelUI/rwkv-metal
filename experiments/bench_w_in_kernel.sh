#!/bin/bash
# A/B флагов затухания и входов ядра WKV: скорость шага и peak footprint (time -l).
# Плечи задаются переменными окружения, порядок плеч в каждом раунде случайный,
# своп пишется перед каждым прогоном (своп делает замер недействительным).
#
#   experiments/bench_w_in_kernel.sh OUT.txt ROUNDS "плечи" -- команда python и аргументы
#   плечи: base wfp32 wk nat wknat
VENV=.venv-mlx0325
OUT=$1; ROUNDS=$2; ARMS=$3; shift 4
cd ~/Develop/rwkv-metal
for r in $(seq 1 $ROUNDS); do
  for arm in $($VENV/bin/python -c "import random,sys; a=sys.argv[1].split(); random.shuffle(a); print(' '.join(a))" "$ARMS"); do
    case $arm in
      base)  ENVS="RWKV_W_IN_KERNEL=0" ;;              # прежний путь (до 0.5.0)
      wfp32) ENVS="RWKV_W_IN_KERNEL=0 RWKV_W_FP32=1" ;;
      wk)    ENVS="RWKV_W_IN_KERNEL=1" ;;              # умолчание с 0.5.0
      nat)   ENVS="RWKV_W_IN_KERNEL=0 WKV_NATIVE_INPUTS=1" ;;
      wknat) ENVS="RWKV_W_IN_KERNEL=1 WKV_NATIVE_INPUTS=1" ;;
    esac
    SW=$(sysctl -n vm.swapusage | awk '{print $6}')
    RES=$(env $ENVS /usr/bin/time -l $VENV/bin/python "$@" 2>&1)
    PEAK=$(echo "$RES" | grep "peak memory footprint" | awk '{printf "%.0f", $1/1048576}')
    LINE=$(echo "$RES" | grep RESULT | tail -1)
    ERR=$(echo "$RES" | grep -E "Error|Traceback" | head -1)
    echo "arm=$arm round=$r swap_used=$SW peak_MB=$PEAK $LINE $ERR" | tee -a $OUT
  done
done
