#!/bin/bash
# smoke246.sh (box2; setsid nohup ... < /dev/null &) -- w246: 4-card smoke of the new <=1-deep-trace/rank plan on COPIES only.
# Waits for no running queue job, takes card locks 0-3 in order, runs (each window skipped when its marker exists):
#   A  smoke25: steps 0 -> MAXA (120) from scratch, the finals 2.50 r6 flags, snapshots on
#   B  smoke25 resumed from its state.pt to MAXA + 10 (state / prefix-rebuild path)
#   C1 deep1: smoke25's state moved to plan step DEEP1 (1080) and 20 steps there
#   C2 deep2: the same state moved to plan step DEEP2 (754) and 20 steps there
# The trainer is a COPY of the deployed r6 in W/code/tools/qad/qad220 (md5 c76c8196703c004e109f22781f485f55); QROOT is read
# only (qenv.sh for paths). The two deep steps are the top non-overlapping 20-step depth windows of plan246.
# A sampler logs MemAvailable + VRAM every 10 s. Cards are released at the end or on error.
set -u
W=/data/q27/w246; V=$W/code/v3
MAXA=${MAXA:-120}; DEEP1=${DEEP1:-1080}; DEEP2=${DEEP2:-754}
DEADLINE=${DEADLINE:-$(date -d '+4 hours' +%s)}
source /data/q27/queue/code/tools/qad/qadq/qenv.sh box2
log() { echo "$(TZ=America/Chicago date '+%m-%d %-I:%M:%S %p CST') $*" | tee -a $W/smoke.log; }
clog() { echo "$(TZ=America/Chicago date '+%m-%d %-I:%M %p CST') w246 $*" >> $W/cards.log; }
mark() { echo "$1 $(TZ=America/Chicago date '+%m-%d %-I:%M:%S %p CST') CT" >> $W/report-progress.log; }
TRAINER=$V/qad220/qad220.py; MKSTATE=$V/qad233/mkstate233.py; SMK=$V/qad236/smk236.py
log "smoke246 waiting for no running queue job (deadline $(TZ=America/Chicago date -d @$DEADLINE '+%-I:%M %p CST'))"
while true; do
  [ $(date +%s) -lt $DEADLINE ] || { log "deadline passed without free cards: nothing run"; mark "SMOKE246 VERDICT deadline"; exit 3; }
  busy=$($PY $CODE/tools/qad/qadq/qq.py status $QROOT | awk '$2 == "running"' | wc -l)
  if [ "$busy" = 0 ]; then
    fds=(); ok=1
    for c in 0 1 2 3; do eval "exec {l}>$W/lock-card$c"; if flock -n $l; then fds+=($l); else ok=0; eval "exec $l>&-"; break; fi; done
    [ $ok = 1 ] && break
    for f in "${fds[@]}"; do eval "exec $f>&-"; done
  fi
  sleep 60
done
clog "takes cards 0,1,2,3 (w246 smoke)"; log "cards 0-3 held"; T0=$(date +%s); mark "SMOKE246 START"
smp=
release() { [ -n "$smp" ] && kill $smp 2>/dev/null; clog "releases cards 0,1,2,3 (w246 smoke, held $(( ($(date +%s) - T0) / 60 )) min)"; log "cards released"; }
trap release EXIT
AV=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); log "MemAvailable ${AV} GB"
DF=$(df -BG /data/q27 | awk 'NR==2{print $4}'); log "/data/q27 free ${DF}"
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864 PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256
SIZE=2.50
FIN=(--lr 2.5e-4 --V 24 --plan231 $W/out/plan246.json --pipe-procs --split-layers 32 --state-early --evict-fit --pipe-ahead 4 --state-budget-gb 10.5,9.5
     --state-card-gb 6.5,5.5 --card-mem-gb 29.5 --park-pool-gb 12 --pool-strict --a8-int8 --compile-scales --compile-ew --attn-gqa --cap 262144)
run() {   # run OUT flags...: the 4 stage processes as qrun.sh starts them for 0,1+2,3; rc = the first failing rank's
  local OUT=$1; shift; mkdir -p $OUT
  local ARGS=(--model $MODEL --level $IN/lv/$SIZE/trunk --chunks @$CHUNKS --calib $CALIB --pools $IN/pools214.json --pool train214 --genmask $IN/genmask
    --head $IN/lv/$SIZE/head --head-perm $IN/lv/$SIZE/R16.npy --ab $IN/lv/$SIZE/ab.safetensors --budgets 14.8e6 --fixed-eval 20000 --fe-every 12 --monitor 0
    --build-lock $W/build.lock --save-every 12 "$@")
  ( while true; do v=""; for c in 8 7 6 5; do v="$v $(awk '{printf "%.2f", $1/2^30}' /sys/class/drm/card$c/device/mem_info_vram_used)"; done   # box2 GPU 0-3 = drm card8,7,6,5
      echo "$(date +%T) $(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)$v" >> $OUT/mem.log; sleep 10; done ) & smp=$!
  local pids=() r rc=0 left=4 dp p
  for r in 0 1 2 3; do
    local lg=$OUT/stdout.log; [ $r -gt 0 ] && lg=$OUT/stdout-r$r.log
    env ROCR_VISIBLE_DEVICES=$r RANK=$r WORLD_SIZE=4 LOCAL_RANK=0 QAD_STAGES=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29760 nice -n 5 $PY $TRAINER $OUT "${ARGS[@]}" >> $lg 2>&1 < /dev/null &
    pids+=($!)
  done
  while [ $left -gt 0 ]; do
    wait -n -p dp "${pids[@]}"; r=$?; left=$((left - 1))
    if [ $r -ne 0 ] && [ $rc -eq 0 ]; then rc=$r; log "a rank (pid $dp) rc $r: stopping the others"; kill "${pids[@]}" 2>/dev/null; fi
    pids=($(for p in "${pids[@]}"; do [ $p != $dp ] && echo $p; done))
  done
  kill $smp; smp=; return $rc
}
stats() { $PY $SMK "$1" $2 $3 > "$1/$4.part" && mv "$1/$4.part" "$1/$4"; }
S=$W/smoke25
if [ ! -e $S/.doneA ]; then log "A: smoke25 steps 0 -> $MAXA"; run $S "${FIN[@]}" --snap-at auto --max-steps $MAXA; rc=$?; log "A rc $rc"; [ $rc = 0 ] || exit $rc; touch $S/.doneA; stats $S 0 $MAXA smkA.json; mark "SMOKE246 A"; fi
if [ ! -e $S/.doneB ]; then log "B: smoke25 resumed -> $((MAXA + 10))"; run $S "${FIN[@]}" --snap-at auto --max-steps $((MAXA + 10)); rc=$?; log "B rc $rc"; [ $rc = 0 ] || exit $rc; touch $S/.doneB; stats $S $MAXA $((MAXA + 10)) smkB.json; mark "SMOKE246 B"; fi
for k in 1 2; do
  eval D=\$DEEP$k; O=$W/deep$k
  if [ ! -e $O/.done ]; then
    log "C$k: deep$k at plan step $D, 20 steps"; mkdir -p $O
    [ -e $O/state.pt ] || $PY $MKSTATE $S/state.pt $D $O/state.pt
    run $O "${FIN[@]}" --snap-at none --max-steps $((D + 20)); rc=$?; log "C$k rc $rc"; [ $rc = 0 ] || exit $rc; touch $O/.done
    stats $O $D $((D + 20)) smkC.json; mark "DEEP246 C$k"
  fi
done
log "smoke246 done ($(( ($(date +%s) - T0) / 60 )) min on the cards)"
mark "SMOKE246 VERDICT pass"
