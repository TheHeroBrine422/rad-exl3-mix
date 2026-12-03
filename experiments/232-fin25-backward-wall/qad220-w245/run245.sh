#!/bin/bash
# run245.sh ARM SIZE LR MAX_STEPS [extra qad220 args]  (w245, box2) -- resume a COPY of a V3.1 finals run
# (QROOT/runs/ARM: state.pt, plan, items, logs; no checkpoints) in /data/q27/w245/runs/ARM with the 6b5061e0
# (w242 b4096 copy-target-only) trainer + the w245 snapshot launcher, and the queue exact T4 flags. Never writes into QROOT/runs.
# The caller holds the four card locks.
# Env: RUNS245 = the copies root (default /data/q27/w245/runs), ALLOC245 = PYTORCH_HIP_ALLOC_CONF override,
#      W245_SNAP = snapshot dir (empty = none), W245_EXTRA = extra trainer args.
set -u
ARM=$1 SIZE=$2 LR=$3 MAXS=$4; shift 4
source /data/q27/queue/code/tools/qad/qadq/qenv.sh box2
W=/data/q27/w245; CODE=$W/code
[ -n "${ALLOC245:-}" ] && export PYTORCH_HIP_ALLOC_CONF=$ALLOC245
TRAINER=$CODE/tools/qad/qad220/qad220.py; LAUNCH=$CODE/experiments/232-fin25-backward-wall/qad220-w245/launch245.py
export QAD_PIPELINE=$CODE/tools/pipeline
OUT=${RUNS245:-$W/runs}/$ARM
if [ ! -e $OUT/state.pt ]; then
  mkdir -p $OUT
  for f in /data/q27/queue/runs/$ARM/*; do
    b=$(basename $f); case $b in ckpt-*|STOP) continue;; esac
    case $b in run*.log|stdout*.log) cp -a $f $OUT/orig-$b;; *) cp -a $f $OUT/$b;; esac
  done
fi
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864
# W245_NO_EVICT_FIT=1 drops the placement-only --evict-fit flag (candidate F); default keeps the original T4 flags.
EVFIT=(--evict-fit); [ "${W245_NO_EVICT_FIT:-}" = 1 ] && EVFIT=()
ARGS=(--model $MODEL --level $IN/lv/$SIZE/trunk --chunks @$CHUNKS \
  --calib $CALIB --pools $IN/pools214.json --pool train214 --genmask $IN/genmask --head $IN/lv/$SIZE/head --head-perm $IN/lv/$SIZE/R16.npy --ab $IN/lv/$SIZE/ab.safetensors \
  --budgets 14.8e6 --fixed-eval 20000 --fe-every 12 --monitor 0 --build-lock $BUILD_LOCK --save-every 12 \
  --lr $LR --V 24 --plan231 /data/q27/w236/plan236.json --pipe-procs --split-layers 32 --state-early "${EVFIT[@]}" --pipe-ahead 4 --state-budget-gb 10.5,9.5 \
  --state-card-gb 5.5,4.5 --card-mem-gb 29.5 --park-pool-gb 16 --pool-strict --a8-int8 --compile-scales --compile-ew --attn-gqa --cap 262144 --snap-at auto \
  --max-steps $MAXS ${W245_EXTRA:-} "$@")
GRP=(0 1 2 3); PORT=29470; pids=()
for r in 0 1 2 3; do
  log=$OUT/stdout.log; [ $r -gt 0 ] && log=$OUT/stdout-r$r.log
  env ROCR_VISIBLE_DEVICES=${GRP[$r]} RANK=$r WORLD_SIZE=4 LOCAL_RANK=0 QAD_STAGES=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT nice -n 5 $PY $LAUNCH $TRAINER $OUT "${ARGS[@]}" >> $log 2>&1 &
  pids+=($!)
done
echo "$(date -u +%FT%TZ) $OUT ranks ${pids[*]} alloc ${PYTORCH_HIP_ALLOC_CONF:-} snap ${W245_SNAP:-} extra ${W245_EXTRA:-} args $*" >> $W/run245.log
rc=0
for p in "${pids[@]}"; do wait -n; r_=$?; if [ $r_ -ne 0 ] && [ $rc -eq 0 ]; then rc=$r_; for q in "${pids[@]}"; do kill $q 2>/dev/null; done; fi; done
echo "$(date -u +%FT%TZ) $OUT rc $rc" >> $W/run245.log
exit $rc
