#!/bin/bash
# gd_stats.sh TAG KPATCH [KP_P] -- захват вызова WKV fwd+bwd с правкой, профиль gpudebug, сводка обратного ядра
# в /tmp/opt2912/gd_TAG.txt; трасса -- /tmp/opt2912/gd_TAG.gputrace (удаляется после сводки, если GD_KEEP не задан)
cd ~/Develop/rwkv-metal
TAG=$1; TR=/tmp/opt2912/gd_$TAG.gputrace; OUT=/tmp/opt2912/gd_$TAG.txt
rm -rf "$TR"
MTL_CAPTURE_ENABLED=1 KPATCH=$2 KP_P=$3 .venv/bin/python experiments/opt2912/kp_run.py experiments/opt2912/gpu_capture.py --v3 1 --out $TR > $OUT 2>&1
printf 'profile run --exec serial --embed\nwait\n' | gpudebug -q -t $TR --oneshot --timeout 200 >> $OUT 2>&1
printf 'profile load\nwait\ngo performance/shaders\nlist\ninfo performance/shaders/comp0\ngo /performance/timeline/counters/occupancy\nlist\n' \
  | gpudebug -q -t $TR --oneshot --timeout 200 > $OUT.prof 2>&1
cat $OUT.prof >> $OUT; rm -f $OUT.prof
[ -z "$GD_KEEP" ] && rm -rf "$TR"
echo GD_DONE >> $OUT
