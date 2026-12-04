#!/bin/bash
# w271 bsrv.sh (w253 / w256's, for box2) BUILD TAG RAD EMB(ram|vram) DF(on|off) [MAXLEN] [BENCHARGS...] -- one speed row on box2:
# env CARD (HIP index, default 3), TP (1 | 2; TP 2 = CARD,CARD2, default 3,2; TP 4 = 0..3), NSEQ (8), MBT (2048), KV (bf16), PROF=1 (profile-ops),
# MODEL (yaml model key, default q), EXTRA (extra model yaml lines, '|' = newline). Holds /data/q27/locks/card<N>.lock (+ ram.lock shared) for the
# whole row. BUILD -> RADIANCE_HOME /data/q27/w271/home-BUILD on the stock 2.4.1 binary (/data/w253/sdk). Server YAML: bf16 KV, DFlash2 on = the
# container's drafter, off = num-speculative-tokens 0. Client bench61.py (or regress53.py with CLIENT=regress) -> res/TAG.{jsonl,smi.csv,serve.log}.
# Restartable: skipped when res/TAG.done exists.
set -u
W=/data/q27/w271
CARD=${CARD:-3}; CARD2=${CARD2:-2}; TP=${TP:-1}; L=/data/q27/locks
case $TP in 1) CARDS=$CARD;; 2) CARDS="$CARD $CARD2";; 4) CARDS="0 1 2 3";; *) echo "TP?"; exit 2;; esac
if [ -z "${BSRV_LOCKED:-}" ]; then
  LK=""; for c in $(echo $CARDS | tr ' ' '\n' | sort -n); do LK="$LK flock $L/card$c.lock"; done
  BSRV_LOCKED=1 exec $LK flock -s $L/ram.lock "$0" "$@"; fi
BUILD=$1 TAG=$2 RAD=$3 EMB=$4 DF=$5 ML=${6:-40960}; shift; shift; shift; shift; shift; [ $# -gt 0 ] && shift
R=$W/res; mkdir -p $R; PORT=${PORT:-$((8261 + CARD))}
[ -e $R/$TAG.done ] && { echo "$TAG done"; exit 0; }
RB=/data/w253/sdk/bin/radiance; RH=$W/home-$BUILD; [ -d $RH ] || { echo "no $RH"; exit 2; }
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=$RH
export ROCR_VISIBLE_DEVICES=$(echo $CARDS | tr ' ' ,)
SPEC=""; [ "$DF" = off ] && SPEC="    num-speculative-tokens: 0"
PA=""
[ "${PROF:-0}" = 1 ] && { SPEC="$SPEC
    profile-ops: true"; PA="--prof"; export RADIANCE_PROFILE_EVERY=${RADIANCE_PROFILE_EVERY:-8}; }
[ -n "${EXTRA:-}" ] && SPEC="$SPEC
$(echo "$EXTRA" | tr '|' '\n' | sed 's/^/    /')"
EMBL=""; [ "$EMB" != - ] && EMBL="    embedding-placement: $EMB"
cat > $R/$TAG.yaml <<YEOF
memory:
  host-headroom-mib: 8192
server:
  host: 127.0.0.1
  port: $PORT
models:
  ${MODEL:-q}:
    model: $(readlink -f $RAD)
    tp: $TP
    kv-cache-dtype: ${KV:-bf16}
    max-model-len: $ML
    max-num-seqs: ${NSEQ:-8}
    max-num-batched-tokens: ${MBT:-2048}
$EMBL
$SPEC
YEOF
rm -f $R/$TAG.jsonl $R/$TAG.smi.csv
$RB --config $R/$TAG.yaml > $R/$TAG.serve.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 240); do
  kill -0 $SP 2>/dev/null || break
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
if [ $ok = 1 ]; then
  SD=$((3 - CARD))
  ( echo "t,$(rocm-smi -d $SD --showpower --showclocks --showtemp --csv | head -1)"; while :; do echo "$(date +%s),$(rocm-smi -d $SD --showpower --showclocks --showtemp --csv | tail -n +2 | head -1)"; sleep 2; done ) > $R/$TAG.smi.csv 2>/dev/null &
  MP=$!
  rocm-smi --showmeminfo vram | grep "Used" > $R/$TAG.vram.txt
  if [ "${CLIENT:-bench}" = regress ]; then
    python3 -I $W/regress53.py --port $PORT --prompts $W/prompts --out $R/$TAG.regress.json --tag $TAG "$@" > $R/$TAG.bench.log 2>&1
  else
    python3 -I $W/bench61.py --port $PORT --prompts $W/prompts --out $R/$TAG.jsonl --tag $TAG --server-log $R/$TAG.serve.log --model ${MODEL:-q} \
     --meta "{\"build\":\"$BUILD\",\"rad\":\"$(basename $RAD)\",\"emb\":\"$EMB\",\"df\":\"$DF\",\"tp\":$TP,\"cards\":\"$CARDS\"}" $PA "$@" > $R/$TAG.bench.log 2>&1
  fi
  echo "bench rc=$?" >> $R/$TAG.bench.log
  rocm-smi --showmeminfo vram | grep "Used" >> $R/$TAG.vram.txt
  kill $MP 2>/dev/null; touch $R/$TAG.done
else
  echo "no health: $(grep -m1 '^E ' $R/$TAG.serve.log | cut -c1-300)" > $R/$TAG.fail
fi
kill $SP 2>/dev/null
for i in $(seq 1 30); do kill -0 $SP 2>/dev/null || break; sleep 1; done
kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null
if [ "${PROF:-0}" = 1 ] && [ $ok = 1 ]; then   # per-unit windows out of the cumulative tables, then drop the (large) log's tables
  (cd $W && python3 -I profwin.py $TAG $RADIANCE_PROFILE_EVERY >> $R/$TAG.bench.log 2>&1) && grep -v "^ \+[0-9]\+ \+[0-9.]\+ \+[0-9.]\+ \+\(dev\|host\) " $R/$TAG.serve.log > $R/$TAG.serve.trim && mv $R/$TAG.serve.trim $R/$TAG.serve.log
fi
echo "$TAG ok=$ok"
