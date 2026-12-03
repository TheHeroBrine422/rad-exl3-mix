#!/bin/bash
# wm10.sh -- w124 #164 scope 3 on box2, the last units: (1) decode step timing with speculation at 2400-token requests
# (wm9's 600-token requests finished inside dstep's window at ~3.4 tokens a step: "count moved"), OFF / ON (K4AV dev7) and
# IQRoff / IQRon (stock), C 1 / C 4 short and C 1 8k, interleaved twice; (2) K4AV scored with today's kernels (frozen
# home: the trunk only), its rows against dev7's (wm9): the port leaves the trunk's numbers alone. Then K4AV deleted.
# One card. Log /data/q27/w124/logs/wm10.log.
W=/data/q27/w124; Q=/data/q27; RAD=$Q/rad/install/bin/radiance; RFF=$W/rad-ff/build/bin/radiance
HF=$Q/rad/home; HD=$W/home-dev7; P=$W/packs5; R=$W/res10; R9=$W/res9; L=$Q/locks; G=$W/gold/golden-search27c-c-cut13
IQR=$W/ref/qwen3.8-27b-iq4r-s-v4.rad
export LD_LIBRARY_PATH=$W/ff/inst/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p $R
ulimit -n 65536
exec >> $W/logs/wm10.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start (pid $$)"
while :; do
  for c in 3 0 1 2; do
    exec 5>$L/card$c.lock
    if flock -n 5; then CARD=$c; break 2; fi
    exec 5>&-
  done
  sleep 30
done
exec 4>$L/ram.lock; flock -s 4
say "card $CARD + ram.lock shared"
if [ ! -f $R/kld-K4AV-frozen.json ]; then
  ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$HF timeout 1800 $RAD --model $P/K4AV.rad --tp 1 --kv-cache-dtype bf16 \
    --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $R/kld-K4AV-frozen.json.part \
    > $R/kld-K4AV-frozen.log 2>&1 && mv $R/kld-K4AV-frozen.json.part.rows $R/kld-K4AV-frozen.json.rows && mv $R/kld-K4AV-frozen.json.part $R/kld-K4AV-frozen.json
  cmp -s $R/kld-K4AV-frozen.json.rows $R9/kld-K4AV-on.json.rows && say "K4AV frozen vs dev7 AQ on: rows byte-identical" || say "K4AV frozen vs dev7: rows DIFFER ($(python3 -c "import json; print(json.load(open('$R/kld-K4AV-frozen.json'))['all']['kld']['mean'])" 2>&1))"
fi
up() {   # up TAG HOME MODEL [radiance args]
  local t=$1 h=$2 m=$3 i=0; shift 3
  PORT=$((8124 + CARD))
  QWEN35_EXL3_AQ=1 ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h $RFF --model $m --tp 1 --kv-cache-dtype bf16 --max-model-len 12288 \
    --max-num-seqs 4 --mm-max-patches 4096 --host 127.0.0.1 --port $PORT "$@" > $R/serve-$t.log 2>&1 &
  SP=$!
  while [ $i -lt 1200 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; i=$((i + 3)); kill -0 $SP 2>/dev/null || break; done
  curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null
}
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
st() {   # st TAG HOME MODEL [radiance args]
  local t=$1 h=$2 m=$3; shift 3
  [ -f $R/$t.done ] && return 0
  say "serve $t"
  if up $t $h $m "$@"; then
    P=$PORT PROMPT=$W/prompts/short.txt LEVELS="1 4" MT=2400 bash $W/tools/dstep.sh > $R/dstep-$t-short.txt 2>&1
    P=$PORT PROMPT=$W/prompts/ctx8k.txt LEVELS="1" MT=2400 bash $W/tools/dstep.sh > $R/dstep-$t-8k.txt 2>&1
    curl -s -m 10 http://127.0.0.1:$PORT/metrics > $R/metrics-$t.txt
    touch $R/$t.done
  else say "serve $t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  down
}
for r in 1 2; do
  st OFF-r$r $HD $P/K4AV.rad --num-speculative-tokens 0; st ON-r$r $HD $P/K4AV.rad
  st IQRoff-r$r $HF $IQR --num-speculative-tokens 0; st IQRon-r$r $HF $IQR
done
ls $R/ON-r2.done $R/kld-K4AV-frozen.json > /dev/null 2>&1 && rm -f $P/K4AV.rad && say "K4AV deleted"
exec 4>&- 5>&-
say "ALL DONE (card $CARD released)"
