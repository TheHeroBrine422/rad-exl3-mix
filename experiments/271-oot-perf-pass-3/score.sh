#!/bin/bash
# w271 score.sh BUILD NAME RAD [EMB(ram|vram)] [MBT] [GOLDEN] -- one radiance --kld-ref read on box2 (card $CARD, default 2; TP=2: CARD + CARD2;
# under the card locks + ram.lock shared). w253 / w256's settings (bf16 KV, max-model-len 16448, max-num-seqs 1, A8 as stored); BUILD ->
# RADIANCE_HOME /data/q27/w271/home-BUILD on the stock binary $RB (default 2.5.0, w271c; 2.4.1 = /data/w253/sdk/bin/radiance). MBT (max-num-batched-tokens, default the engine's) caps a step's rows:
# 64 / 128 run the prefill through the verify kernels (T 64 / 128 rows a launch) instead of the A8 path, so the KLD reads those paths' numerics.
# Environment passes through (EXL3I_INT8_VERIFY=1). Output scores/NAME.json(.rows), .part then renamed. Default golden: jc228 (a retired judge).
set -u
BUILD=$1 NAME=$2 RAD=$3 EMB=${4:-ram} MBT=${5:-0} G=${6:-/data/q27/queue/slices/golden-jc228}
CARD=${CARD:-2}; CARD2=${CARD2:-3}; TP=${TP:-1}; L=/data/q27/locks
W=/data/q27/w271; O=$W/scores; mkdir -p $O
RB=${RB:-/data/q27/w271/sdk250/bin/radiance}; RH=$W/home-$BUILD; [ -d $RH ] || { echo "no $RH"; exit 2; }
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
if [ $TP = 2 ]; then export ROCR_VISIBLE_DEVICES=$CARD,$CARD2; LK="flock $L/card$(( CARD < CARD2 ? CARD : CARD2 )).lock flock $L/card$(( CARD < CARD2 ? CARD2 : CARD )).lock"
else export ROCR_VISIBLE_DEVICES=$CARD; LK="flock $L/card$CARD.lock"; fi
Y=$O/$NAME.yaml
MB=""; [ "$MBT" != 0 ] && MB="    max-num-batched-tokens: $MBT"
EMBL=""; [ "$EMB" != - ] && EMBL="    embedding-placement: $EMB"
cat > $Y <<YEOF
memory:
  host-headroom-mib: 8192
models:
  $NAME:
    model: $(readlink -f $RAD)
    tp: $TP
    kv-cache-dtype: bf16
    max-model-len: 16448
    max-num-seqs: 1
$MB
$EMBL
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
t0=$(date +%s)
RADIANCE_HOME=$RH $LK flock -s $L/ram.lock $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
