#!/bin/bash
# w253 bsrv.sh BUILD TAG RAD EMB(ram|vram) DF(on|off) [MAXLEN] [BENCHARGS...] -- one speed row on BOX2 card $CARD (env CARD, default 3; TP=2 takes CARD and CARD2), under /data/q27/locks/card<N>.lock (+ ram.lock shared) for the whole row:
# radiance server (YAML: tp 1, bf16 KV, max-num-seqs 8, max-num-batched-tokens $MBT (2048), max-num-seqs $NSEQ (8), max-model-len MAXLEN default 40960, DFlash2 on = default drafter,
# off = num-speculative-tokens 0), bench53.py over the OpenAI API, rocm-smi sampler (power / sclk / temp every 2 s) -> res/TAG.{jsonl,smi.csv,serve.log}.
# Restartable: skipped when res/TAG.done exists. ours / oot as in score.sh.
set -u
W=/data/w253
CARD=${CARD:-3}; CARD2=${CARD2:-2}; TP=${TP:-1}; L=/data/q27/locks
if [ -z "${BSRV_LOCKED:-}" ]; then
  if [ $TP = 2 ]; then BSRV_LOCKED=1 exec flock $L/card$CARD.lock flock $L/card$CARD2.lock flock -s $L/ram.lock "$0" "$@"; fi
  BSRV_LOCKED=1 exec flock $L/card$CARD.lock flock -s $L/ram.lock "$0" "$@"; fi
BUILD=$1 TAG=$2 RAD=$3 EMB=$4 DF=$5 ML=${6:-40960}; shift; shift; shift; shift; shift; [ $# -gt 0 ] && shift
R=$W/res; mkdir -p $R; PORT=${PORT:-8253}
[ -e $R/$TAG.done ] && { echo "$TAG done"; exit 0; }
case $BUILD in
  ours) RB=/data/q27/w206/install/bin/radiance; RH=/data/q27/w206/install/share/radiance;;
  oot)  RB=$W/sdk/bin/radiance; RH=$W/oot-home;;
  *) echo "build?"; exit 2;;
esac
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin LD_LIBRARY_PATH=/opt/rocm-10.1/lib:/data/q27/ffmpeg-libs RADIANCE_HOME=$RH ROCR_VISIBLE_DEVICES=$([ $TP = 2 ] && echo $CARD,$CARD2 || echo $CARD)
SPEC=""; [ "$DF" = off ] && SPEC="    num-speculative-tokens: 0"
cat > $R/$TAG.yaml <<YEOF
memory:
  host-headroom-mib: 8192
server:
  host: 127.0.0.1
  port: $PORT
models:
  q:
    model: $(readlink -f $RAD)
    tp: $TP
    kv-cache-dtype: bf16
    max-model-len: $ML
    max-num-seqs: ${NSEQ:-8}
    max-num-batched-tokens: ${MBT:-2048}
    embedding-placement: $EMB
$SPEC
YEOF
rm -f $R/$TAG.jsonl $R/$TAG.smi.csv
$RB --config $R/$TAG.yaml > $R/$TAG.serve.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 150); do
  kill -0 $SP 2>/dev/null || break
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
if [ $ok = 1 ]; then
  ( echo "t,$(rocm-smi -d $((3-CARD)) --showpower --showclocks --showtemp --csv | head -1)"; while :; do echo "$(date +%s),$(rocm-smi -d $((3-CARD)) --showpower --showclocks --showtemp --csv | tail -n +2 | head -1)"; sleep 2; done ) > $R/$TAG.smi.csv 2>/dev/null &
  MP=$!
  rocm-smi --showmeminfo vram | grep "Used" > $R/$TAG.vram.txt
  if [ "${CLIENT:-bench}" = regress ]; then
    python3 -I $W/regress53.py --port $PORT --prompts $W/prompts --out $R/$TAG.regress.json --tag $TAG "$@" > $R/$TAG.bench.log 2>&1
  else
    python3 -I $W/bench53.py --port $PORT --prompts $W/prompts --out $R/$TAG.jsonl --tag $TAG --server-log $R/$TAG.serve.log \
     --meta "{\"build\":\"$BUILD\",\"rad\":\"$(basename $RAD)\",\"emb\":\"$EMB\",\"df\":\"$DF\"}" "$@" > $R/$TAG.bench.log 2>&1
  fi
  echo "bench rc=$?" >> $R/$TAG.bench.log
  rocm-smi --showmeminfo vram | grep "Used" >> $R/$TAG.vram.txt
  kill $MP 2>/dev/null; touch $R/$TAG.done
else
  echo "no health: $(grep -m1 '^E ' $R/$TAG.serve.log | cut -c1-300)" > $R/$TAG.fail
fi
kill $SP 2>/dev/null; sleep 3; kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null
echo "$TAG ok=$ok"
