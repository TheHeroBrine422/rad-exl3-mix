#!/bin/bash
# run191.sh NAME CARDS [qad191.py args] (w170, #191) -- one qad191.py job on box2's CARDS (comma list of HIP indices; a
# training arm takes one card, --make-taps two), every card lock held for the whole job (flock -n: exits 75 if one is
# busy). The student is the 2.5 incumbent's served form (env.sh: virtual level, mad R16 head, K1.75 trellis token
# table, T4 a / b) on #181's data (w154's goldens + gen masks, the calib qad pool) at a 1M gen-row budget, the fixed
# eval set held out, no search-pool monitor. Restartable: rerun the same line (OUT/state.pt, OUT/block.pt resume).
set -u
NAME=$1 CARDS=$2; shift 2
cd /data/q27/w170 && source env.sh
OUT=$W/runs/$NAME; mkdir -p $OUT
for c in ${CARDS//,/ }; do
  eval "exec {fd}>/data/q27/locks/card$c.lock"; flock -n $fd || { echo "card $c busy"; exit 75; }
done
ls -d $G154/gold/*/ | sed 's:/$::' > $W/chunks191.txt
echo "$(TZ=America/Chicago date '+%m-%d %-I:%M %p CST') $NAME start on cards $CARDS: $*" >> $W/run191.log
rm -f $OUT/STOP                      # a relaunch is deliberate (the memory guard stops runs with OUT/STOP; they resume here)
# glibc: a fixed mmap threshold (no dynamic raise), so the per-segment CPU copies of the carried states (up to ~0.5 GB,
# growing with the position) are returned to the OS when freed (11-15: RSS crept ~0.3 GB a step a run without this)
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864
# (L arms: the bf16 adapter GEMMs faulted in a Tensile kernel on hipBLASLt and rocBLAS alike, 11-15; qad191 now runs
# the adapters in f32 (use_lora32) and every arm uses the same GEMM backend and env)
ROCR_VISIBLE_DEVICES=$CARDS nice -n 5 $PY $CODE/tools/qad/qad191/qad191.py $OUT --model $MODEL --level $VL --chunks @$W/chunks191.txt \
  --calib $CALIB --pools $POOLS --genmask $G154/genmask --head $HD --head-perm $PERM --emb $EMB --ab $AB \
  --budgets 1e6 --fixed-eval 30000 --fe-every 1000 --monitor 0 --build-lock $W/build.lock "$@" >> $OUT/stdout.log 2>&1
rc=$?
echo "$(TZ=America/Chicago date '+%m-%d %-I:%M %p CST') $NAME rc $rc" >> $W/run191.log
exit $rc
