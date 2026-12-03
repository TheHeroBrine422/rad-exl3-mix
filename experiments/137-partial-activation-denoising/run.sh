#!/bin/bash
# run.sh -- #137 (RULES.md): partial activation denoising H' = H + rho N vs equal-trace damping, 0.8B, K3 / K2, seeds
# 0 / 1, on today's ladder stack (q2b.sh i8 + H_out dy (C18, sigma_out 0.01) + swj). 4070. Idempotent: every unit is
# skipped by its output (noise sources by .done, H' dirs by .done, arms by their score files; ourq resumes from its
# shards); every GPU unit holds /data/yb/gpu.lock (each < 15 min). Stop: touch /data/yb/w103/STOP (checked between units).
# W103_ENV=FILE (sourced after the defaults) moves it to another machine: paths, PY, Q2B, CARD_LOCK / RAM_LOCK (card lock
# exclusive, then ram lock shared), ALLOC_CONF; GS1 empty skips the search1 reproduction (gpubox/env.sh: gpubox card 0).
# Steps: per K, the noise source (seed-3 stack quant -> swj -> moments --mode quant on fit-pool windows -> H' dirs,
# gate G0), then the arms seed 0 (K3, K2), seed 1 (K3, K2); report.py after every arm.
P=/workspace/rad-exl3-mix/proxy2b X2=$P/exp/w02-fixedscale D7=$P/exp/w07-denoise
SNAP=$(dirname "$(readlink -f "$0")")
M=/data/models/qwen35-08b F=/data/g08-fit1 H=/data/h08/calib META=/data/challenge/calib-meta
O=${W103_OUT:-/data/yb/w103} C18=/data/yb/c18/hdiag-snap1024-dy
GS2=/data/g08-search2 GS3=/data/g08-search3 GS1=/data/g08-search1 D12=/data/yb/d1112
PY=python3 Q2B="$P/q2b.sh 08" CARD_LOCK= RAM_LOCK=
[ -n "$W103_ENV" ] && . "$W103_ENV"
X2=$P/exp/w02-fixedscale D7=$P/exp/w07-denoise
HO=(--hout $C18 --sigma-reg-out 0.01)
RHOS="25 10 50"   # rho x 100, run order (the middle value first)
export PYTORCH_CUDA_ALLOC_CONF=${ALLOC_CONF-expandable_segments:True} VRAM_CAP_GB=${VRAM_CAP_GB:-7.2} OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
[ -z "$PYTORCH_CUDA_ALLOC_CONF" ] && unset PYTORCH_CUDA_ALLOC_CONF
export POOLS=${POOLS:-/workspace/rad-exl3-mix/corpora/pools/pools-v3.json}
mkdir -p $O; cd /tmp
log() { echo "$(date -u +%T) $*" | tee -a $O/result.txt; }
stopped() { [ -f $O/STOP ]; }
lock() { if [ -n "$CARD_LOCK" ]; then exec 9>$CARD_LOCK; flock 9; exec 8>$RAM_LOCK; flock -s 8; else exec 9>/data/yb/gpu.lock; flock 9; fi; }
unlock() { [ -n "$CARD_LOCK" ] && flock -u 8; flock -u 9; }
sfx() { [ $1 = 0 ] && echo "" || echo "_s$1"; }
nq() { ls $1/*.safetensors 2>/dev/null | wc -l; }
rho() { $PY -c "print($1 / 100)"; }
ev() { local tag=$1 wq=$2 g=$3 r; [ -f $O/$tag.f32 ] && return 0
  r=$($PY $P/evalq.py $M $g --wq $wq --out $O/$tag.f32 2>> $O/eval.err | tail -n 1 | grep -o '"kld": [0-9.e-]*, "top1": [0-9.]*')
  [ -f $O/$tag.f32 ] || { log "EVAL FAIL $tag"; return 1; }; log "$tag: $r"; }
pair() { local a=$1 b=$2 g=$3 fa=${4:-$O/$1.f32}
  grep -qF "pair $a -> $b: \"ratio\"" $O/result.txt 2>/dev/null && return 0
  [ -f $fa ] && [ -f $O/$b.f32 ] || return 1
  log "pair $a -> $b: $($PY $P/pcmp.py $g $fa $O/$b.f32 | grep -o '"ratio": [0-9.]*, "diff": [0-9.e-]*, "se": [0-9.e-]*, "z": [0-9.e-]*.*')"; }
q2b() { local d=$1; shift; $Q2B "$@" > $d.log 2>&1; }
report() { $PY $SNAP/report.py $O > $O/report.md.part 2>> $O/report.err && mv $O/report.md.part $O/report.md; }

# quant+swj K SEED TAG [ourq args]: stack (trunk quant with H_out, then swj) -> $O/q-TAG_swj/wq (untouched = links)
stack() { local k=$1 s=$2 t=$3; shift 3; local qd=$O/q-$t sw=$O/q-${t}_swj
  if [ ! -f $sw/.done ] && [ $(nq $qd/wq) -lt 150 ]; then
    lock; q2b $qd $k i8 $qd "$@" "${HO[@]}" --seed-offset $s; unlock
    [ $(nq $qd/wq) -ge 150 ] || { log "QUANT FAIL $t"; return 1; }; fi
  if [ ! -f $sw/.done ]; then mkdir -p $O/q-${t}src; ln -sfn $qd/wq $O/q-${t}src/wq; rm -rf $sw $O/q-${t}_swu
    lock; $PY $X2/swiglufit.py $M $O/q-${t}src $F $sw $O/q-${t}_swu > $sw.log 2>&1; unlock
    [ -f $sw/.done ] || { log "SWIGLUFIT FAIL $t"; return 1; }; fi; }
clean() { local t=$1; rm -rf $O/q-$t/wq $O/q-${t}_swj/wq $O/q-${t}_swu $O/q-${t}src; }

# nsrc K: N from the seed-3 stack (never an evaluated seed), fit-pool windows; H' dirs for every rho; gate G0
nsrc() { local k=$1 t=k$1src mo=$O/mom-k$1; stopped && return 1
  if [ ! -f $mo/.done ]; then
    stack $k 3 $t || return 1
    for r in 0-11 12-23; do lock
      $PY $D7/moments.py $M $META $mo --layers $r --pools fit --tokens 2000000 --mode quant --wq $O/q-${t}_swj/wq --seed 0 >> $mo.log 2>&1
      local rc=$?; unlock; [ $rc = 0 ] || { log "MOMENTS FAIL k$k $r"; return 1; }; done
    [ $(nq $mo) = 96 ] || { log "MOMENTS FAIL k$k: $(nq $mo) groups"; return 1; }
    touch $mo/.done; log "moments k$k: $(grep '^MOMENTS DONE' $mo.log | tail -n 1)"; clean $t; fi
  if ! grep -q "G0 PASS k$k" $O/result.txt 2>/dev/null; then
    rm -rf $O/hp-k$k-g0
    if $PY $SNAP/mkhp.py $H $mo $O/hp-k$k-g0 --rho 0 --mode noise > $O/hp-k$k-g0.log 2>&1 &&
       $PY $SNAP/mkhp.py $H $mo $O/hp-k$k-g0d --rho 0 --mode damp >> $O/hp-k$k-g0.log 2>&1; then
      log "G0 PASS k$k (rho 0: H' == calib H on all $(nq $O/hp-k$k-g0) groups, noise and damp)"; rm -rf $O/hp-k$k-g0 $O/hp-k$k-g0d
    else log "G0 FAIL k$k (see hp-k$k-g0.log)"; return 1; fi; fi
  for r in $RHOS; do for m in n d; do local hp=$O/hp-k$k-$m$r
    [ -f $hp/.done ] && continue; rm -rf $hp
    $PY $SNAP/mkhp.py $H $mo $hp --rho $(rho $r) --mode $([ $m = n ] && echo noise || echo damp) > $hp.log 2>&1 \
      && [ $(nq $hp) = 96 ] && touch $hp/.done || { log "MKHP FAIL k$k $m$r"; return 1; }; done; done
  [ -f $O/nstat-k$k.done ] || { log "N k$k: $($PY $SNAP/report.py --nstat $O/hp-k$k-n25/stats.jsonl)"; touch $O/nstat-k$k.done; }; }

# arm K SEED ARM (r0 | n25 | d25 ...): stack with H' (r0: calib H) -> swj -> search2 + search3; r0 seed 0 also on search1
arm() { local k=$1 s=$2 a=$3; local t=k$k$a$(sfx $s); stopped && return 1
  local rep=0; [ $a = r0 ] && [ $s = 0 ] && [ -n "$GS1" ] && rep=1
  if [ ! -f $O/$t.f32 ] || [ ! -f $O/s3-$t.f32 ] || { [ $rep = 1 ] && [ ! -f $O/s1-$t.f32 ]; }; then
    local hin=(); [ $a != r0 ] && hin=(--hin $O/hp-k$k-$a)
    stack $k $s $t "${hin[@]}" || return 1
    lock; ev $t $O/q-${t}_swj/wq $GS2; ev s3-$t $O/q-${t}_swj/wq $GS3
    [ $rep = 1 ] && ev s1-$t $O/q-${t}_swj/wq $GS1; unlock
    [ -f $O/$t.f32 ] && [ -f $O/s3-$t.f32 ] || return 1
  fi
  clean $t
  [ $rep = 1 ] && [ -f $D12/k${k}ste_swj.f32 ] && pair d1112:k${k}ste_swj s1-$t $GS1 $D12/k${k}ste_swj.f32
  if [ $a != r0 ]; then local b=k${k}r0$(sfx $s); pair $b $t $GS2; pair s3-$b s3-$t $GS3
    if [ ${a:0:1} = n ]; then local d=k${k}d${a:1}$(sfx $s); pair $d $t $GS2; pair s3-$d s3-$t $GS3; fi
    if [ ${a:0:1} = d ]; then local n=k${k}n${a:1}$(sfx $s); pair $t $n $GS2; pair s3-$t s3-$n $GS3; fi; fi
  report; }

[ -f $O/.prep ] || { for p in $M $F $H $META $C18 $GS1 $GS2 $GS3 ${CARD_LOCK:-/data/yb/gpu.lock} $RAM_LOCK; do [ -e $p ] || { log "PREP FAIL: missing $p"; exit 1; }; done
  log "prep ok: code $(cat $P/../REV 2>/dev/null || git -C /workspace/rad-exl3-mix rev-parse --short HEAD) ($(git -C /workspace/rad-exl3-mix status --porcelain quantize proxy2b/*.py proxy2b/*.sh experiments/088-activation-denoising experiments/085-fixed-code-scale-refits | wc -l) dirty files in the code used)"; touch $O/.prep; }
for s in 0 1; do for k in 3 2; do
  stopped && break 2
  nsrc $k || continue
  for a in r0 $(for r in $RHOS; do echo n$r d$r; done); do arm $k $s $a; done
done; done
report
stopped && { log "stopped (STOP)"; exit 0; }
miss=0; for s in 0 1; do for k in 3 2; do for a in r0 $(for r in $RHOS; do echo n$r d$r; done); do
  t=k$k$a$(sfx $s); [ -f $O/$t.f32 ] && [ -f $O/s3-$t.f32 ] || miss=$((miss + 1)); done; done; done
[ $miss = 0 ] && log "W103 DONE" || log "W103 INCOMPLETE: $miss arms missing (see FAIL lines; rerun to retry)"
