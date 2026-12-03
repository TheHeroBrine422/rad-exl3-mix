#!/bin/bash
# gate247.sh VAR  (box2; setsid nohup bash gate247.sh VAR < /dev/null > /data/q27/w247/VAR.out 2>&1 &)
# w247: the plan246 gates for one trainer artifact + flag set, on COPIES only (QROOT is read-only: qenv.sh for paths).
# Env (recorded in $W/VAR/variant.txt at the first start; a restart must give the same values):
#   TRAINER  the qad220.py under test (a copy under $W/code-*)       EXTRA   extra trainer flags (appended: argparse's last value wins)
#   MODE     gates (default): seed40 (shared 4.00 seed state, steps 0 -> 12) -> deep windows (SIZES x WINDOWS, 20 steps each, the last to
#            the budget step 1174) -> smoke 2.50 A (0 -> 120) -> B (resume -> 130); stops at the first failure.
#            ref: the deep windows' first step only (MAXS = D + 1; the deployed trainer's train_kl reference); a failure is logged, not fatal.
#   SIZES    default "4.00 2.50"    WINDOWS  default "1080 754 1154 434"    SNAPONFAIL  1 (default): rerun the first failing window with the
#            allocator history on the failing rank (launch247.py) before exiting.
# Restartable: a step is skipped when its .done exists; a partial step dir is moved aside (.partN) and rerun.
# Locks: /data/q27/locks/card0..3.lock taken in order (cards.log), held for the whole sequence, released at exit.
# Verdicts: "W247 VAR STEP PASS|FAIL ..." lines in $W/progress.log.
set -u
VAR=${1:?variant name}; W=/data/q27/w247; VD=$W/$VAR; D0=$(dirname "$(readlink -f "$0")")
MODE=${MODE:-gates}; SIZES=${SIZES:-"4.00 2.50"}; WINDOWS=${WINDOWS:-"1080 754 1154 434"}; SNAPONFAIL=${SNAPONFAIL:-1}
TRAINER247=${TRAINER:?trainer path}; EXTRA=${EXTRA:-}
LAUNCH=$D0/launch247.py; MKSTATE=$W/code-dep/v3/qad233/mkstate233.py; SMK=$W/code-dep/v3/qad236/smk236.py
BUDGET_STEP=1174; MINAVAIL=15
mkdir -p $VD
source /data/q27/queue/code/tools/qad/qadq/qenv.sh box2
TRAINER=$TRAINER247                                     # qenv.sh sets TRAINER to QROOT's deployed trainer
export MALLOC_MMAP_THRESHOLD_=1048576 MALLOC_TRIM_THRESHOLD_=67108864 PYTORCH_HIP_ALLOC_CONF=garbage_collection_threshold:0.9,max_split_size_mb:256
ts() { TZ=America/Chicago date "+%m-%d %-I:%M:%S %p CST"; }
log() { echo "$(ts) $*" | tee -a $VD/gate.log; }
verdict() { echo "$(ts) W247 $VAR $*" | tee -a $W/progress.log >> $VD/gate.log; }
clog() { echo "$(ts) w247 $VAR $*" >> $W/cards.log; }
MD5=$(md5sum $TRAINER | cut -c1-32)
DESC="TRAINER=$TRAINER md5=$MD5 MODE=$MODE SIZES=$SIZES WINDOWS=$WINDOWS EXTRA=$EXTRA"
if [ -e $VD/variant.txt ]; then [ "$(cat $VD/variant.txt)" = "$DESC" ] || { log "variant.txt differs from this start: $DESC"; exit 2; }
else echo "$DESC" > $VD/variant.txt; fi
LR() { case $1 in 2.50) echo 2.5e-4;; 4.00) echo 3e-5;; 3.00) echo 1e-4;; 2.00) echo 5e-4;; 3.50) echo 6e-5;; esac; }
# the queue's FIN30+ T4 line (finals-jobs246.txt) minus --lr; EXTRA is appended after it
FIN=(--V 24 --plan231 $W/plan246.json --pipe-procs --split-layers 32 --state-early --evict-fit --pipe-ahead 4 --state-budget-gb 10.5,9.5
     --state-card-gb 5.5,4.5 --card-mem-gb 29.5 --park-pool-gb 16 --pool-strict --a8-int8 --compile-scales --compile-ew --attn-gqa --cap 262144)

for c in 0 1 2 3; do eval "exec {fd}>/data/q27/locks/card$c.lock"; clog "waiting for card $c"; flock $fd; clog "took card $c"; done
T0=$(date +%s); log "cards 0-3 held; $DESC"
trap 'clog "released cards 0-3 (held $(( ($(date +%s) - T0) / 60 )) min)"; log "cards released"' EXIT

# run OUT SIZE LIMIT_MIN [trainer flags...]: the 4 stage processes (0, 1 = dp rank 0; 2, 3 = dp rank 1) as qrun.sh starts them; rc = the first
# failing rank's; a sampler logs MemAvailable + VRAM (GiB, GPU 0-3) every 10 s and kills the ranks on MemAvailable < MINAVAIL GB or the time limit
run() {
  local OUT=$1 SIZE=$2 LIM=$3; shift 3; mkdir -p $OUT
  local ARGS=(--model $MODEL --level $IN/lv/$SIZE/trunk --chunks @$CHUNKS --calib $CALIB --pools $IN/pools214.json --pool train214 --genmask $IN/genmask
    --head $IN/lv/$SIZE/head --head-perm $IN/lv/$SIZE/R16.npy --ab $IN/lv/$SIZE/ab.safetensors --budgets 14.8e6 --fixed-eval 20000 --fe-every 12 --monitor 0
    --build-lock $W/build.lock --save-every 12 --lr $(LR $SIZE) "${FIN[@]}" $EXTRA "$@")
  local pids=() r rc=0 left=4 dp p smp
  for r in 0 1 2 3; do
    local lg=$OUT/stdout.log; [ $r -gt 0 ] && lg=$OUT/stdout-r$r.log
    env ROCR_VISIBLE_DEVICES=$r RANK=$r WORLD_SIZE=4 LOCAL_RANK=0 QAD_STAGES=2 MASTER_ADDR=127.0.0.1 MASTER_PORT=29780 nice -n 5 $PY $LAUNCH $TRAINER $OUT "${ARGS[@]}" >> $lg 2>&1 < /dev/null &
    pids+=($!)
  done
  echo "$(ts) ranks ${pids[*]} md5 $MD5 args ${ARGS[*]}" >> $OUT/run247.txt
  ( t0=$(date +%s)
    while true; do v=""; for c in 8 7 6 5; do v="$v $(awk '{printf "%.2f", $1/2^30}' /sys/class/drm/card$c/device/mem_info_vram_used)"; done   # box2 GPU 0-3 = drm card8,7,6,5
      av=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); echo "$(date +%T) $av$v" >> $OUT/mem.log
      if [ $av -lt $MINAVAIL ]; then echo "$(ts) MemAvailable $av GB < $MINAVAIL: killing the ranks" >> $OUT/KILLED; kill ${pids[*]} 2>/dev/null; break; fi
      if [ $(( $(date +%s) - t0 )) -gt $((LIM * 60)) ]; then echo "$(ts) over the $LIM min limit: killing the ranks" >> $OUT/KILLED; kill ${pids[*]} 2>/dev/null; break; fi
      sleep 10; done ) & smp=$!
  while [ $left -gt 0 ]; do
    wait -n -p dp "${pids[@]}"; r=$?; left=$((left - 1))
    if [ $r -ne 0 ] && [ $rc -eq 0 ]; then rc=$r; log "  a rank (pid $dp) rc $r: stopping the others"; kill "${pids[@]}" 2>/dev/null; fi
    pids=($(for p in "${pids[@]}"; do [ $p != $dp ] && echo $p; done))
  done
  kill $smp 2>/dev/null; wait $smp 2>/dev/null; return $rc
}
# check OUT FROM TO: the run's own verdict facts (steps logged, OOM lines, MEMSTATS of all 4 ranks, peaks) as one line
check() {
  $PY - "$1" $2 $3 <<'EOF'
import glob, json, re, sys
d, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
st = [json.loads(l) for l in open(f"{d}/train.jsonl")] if glob.glob(f"{d}/train.jsonl") else []
st = [r for r in st if r.get("what") == "main" and lo < r["step"] <= hi]
oom = sum(open(f).read().count("OutOfMemoryError") for f in glob.glob(f"{d}/stdout*.log"))
ms = {}
for f in glob.glob(f"{d}/stdout*.log"):
    for m in re.finditer(r"\[w247\] RANK=(\d) MEMSTATS (\{.*\})", open(f).read()): ms[int(m[1])] = json.loads(m[2])   # the last record a rank (this run)
vr = [0.0] * 4
try:
    for l in open(f"{d}/mem.log"):
        x = l.split()
        for k in range(4): vr[k] = max(vr[k], float(x[2 + k]))
except FileNotFoundError: pass
ok = len(st) == hi - lo and [r["step"] for r in st] == list(range(lo + 1, hi + 1)) and oom == 0 and len(ms) == 4 \
     and all(z["retries"] == 0 and z["ooms"] == 0 for z in ms.values())
print(("PASS" if ok else "FAIL") + f" steps {lo + 1}-{hi} logged {len(st)} oom_lines {oom} retries {[ms.get(r, {}).get('retries') for r in range(4)]}"
      f" res_peak {[ms.get(r, {}).get('res_peak_gib') for r in range(4)]} vram_max {vr}"
      f" kl_first {st[0]['train_kl'] if st else None} wall_mean {round(sum(r['wall'] for r in st[1:]) / max(1, len(st) - 1), 1) if st else None}"
      f" wall_first {st[0]['wall'] if st else None}")
EOF
}
fresh() { [ -d $1 ] && { local k=1; while [ -e $1.part$k ]; do k=$((k + 1)); done; mv $1 $1.part$k; log "  moved the partial $1 to $1.part$k"; }; mkdir -p $1; }

# seed40: the 4.00 student at step 12 from scratch (the deep windows' 4.00 parameters; shared by every variant)
if [ $MODE = gates ] && [[ " $SIZES " == *" 4.00 "* ]] && [ ! -e $W/seed40/.done ]; then
  log "seed40: 4.00 steps 0 -> 12 ($VAR's trainer)"; fresh $W/seed40
  run $W/seed40 4.00 40 --snap-at none --max-steps 12; rc=$?; v=$(check $W/seed40 0 12)
  verdict "seed40 rc $rc $v"; [ $rc = 0 ] && [ "${v%% *}" = PASS ] || exit 1
  echo "$MD5 $VAR" > $W/seed40/seed-trainer.txt; touch $W/seed40/.done
fi
SEED() { case $1 in 4.00) echo $W/seed40/state.pt;; 2.50) echo $W/smoke25-w246-state.pt;; esac; }

snapped=0
for SIZE in $SIZES; do for D in $WINDOWS; do
  N=w$SIZE-$D; O=$VD/$N; MAXS=$((D + 20)); [ $MAXS -gt $BUDGET_STEP ] && MAXS=$BUDGET_STEP; [ $MODE = ref ] && MAXS=$((D + 1))
  [ -e $O/.done ] && continue
  log "$N: $SIZE at plan step $D -> $MAXS"; fresh $O
  $PY $MKSTATE $(SEED $SIZE) $D $O/state.pt >> $VD/gate.log 2>&1
  run $O $SIZE 60 --snap-at none --max-steps $MAXS; rc=$?; v=$(check $O $D $MAXS)
  [ -e $O/KILLED ] && v="$v killed: $(cat $O/KILLED)"
  verdict "$N rc $rc $v"
  if [ $rc = 0 ] && [ "${v%% *}" = PASS ]; then $PY $SMK $O $D $MAXS > $O/smk.json 2>/dev/null; touch $O/.done; continue; fi
  [ $MODE = ref ] && { touch $O/.done; continue; }
  if [ $SNAPONFAIL = 1 ] && [ $snapped = 0 ]; then
    fr=$(grep -l OutOfMemoryError $O/stdout*.log | head -1); fr=${fr##*stdout}; fr=${fr%.log}; fr=${fr#-r}; [ -z "$fr" ] && fr=0
    S=$VD/snap-$N; log "snapshot rerun of $N on rank $fr -> $S"; fresh $S
    $PY $MKSTATE $(SEED $SIZE) $D $S/state.pt >> $VD/gate.log 2>&1
    W247_SNAP=$S W247_SNAPRANK=$fr run $S $SIZE 60 --snap-at none --max-steps $MAXS; rc2=$?
    verdict "snap-$N rc $rc2 rank $fr $(check $S $D $MAXS) $(ls $S/*.pickle 2>/dev/null)"; snapped=1
  fi
  exit 1
done; done
[ $MODE = ref ] && { log "ref done"; exit 0; }

S=$VD/smoke25
if [ ! -e $S/.doneA ]; then
  log "smokeA: 2.50 steps 0 -> 120"; fresh $S
  run $S 2.50 90 --snap-at auto --max-steps 120; rc=$?; v=$(check $S 0 120); verdict "smokeA rc $rc $v"
  [ $rc = 0 ] && [ "${v%% *}" = PASS ] || exit 1; $PY $SMK $S 0 120 > $S/smkA.json 2>/dev/null; touch $S/.doneA
fi
if [ ! -e $S/.doneB ]; then
  log "smokeB: 2.50 resume -> 130"; cp -a $S/train.jsonl $S/train.jsonl.A 2>/dev/null
  run $S 2.50 40 --snap-at auto --max-steps 130; rc=$?; v=$(check $S 120 130); verdict "smokeB rc $rc $v"
  [ $rc = 0 ] && [ "${v%% *}" = PASS ] || exit 1; $PY $SMK $S 120 130 > $S/smkB.json 2>/dev/null; touch $S/.doneB
fi
verdict "ALL GATES PASS ($DESC)"
