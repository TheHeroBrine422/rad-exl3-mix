#!/bin/bash
# w253 score.sh BUILD(ours|oot) NAME RAD [EMB(ram|vram)] [GOLDEN] -- one radiance --kld-ref read on BOX2 card $CARD (default 3; TP=2: CARD, CARD2), under /data/q27/locks/card<N>.lock + ram.lock shared (queue's qscore.sh settings).
# Same settings as the queue's qscore.sh: tp 1, bf16 KV, max-model-len 16448, max-num-seqs 1, A8 as stored. host-emb files: embedding-placement ram;
# vram files: vram (radiance refuses ram when the quantized token table is also the tied head).
# ours = box2's w206 install (qc-exl3-v3 9a20d9be, core 2.1.0) copied to /data/w253/ours; oot = stock 2.4.1 (/data/w253/sdk) + oot plugins (/data/w253/oot-home).
# Output $W/scores/NAME.json(.rows) (written .part, renamed); skipped when present.
set -u
BUILD=$1 NAME=$2 RAD=$3 EMB=${4:-ram} G=${5:-/data/q27/w217/slices/golden-j217}
CARD=${CARD:-3}; CARD2=${CARD2:-2}; TP=${TP:-1}; L=/data/q27/locks
W=/data/w253; O=$W/scores; mkdir -p $O
case $BUILD in
  ours) RB=/data/q27/w206/install/bin/radiance; RH=/data/q27/w206/install/share/radiance;;
  oot)  RB=$W/sdk/bin/radiance; RH=$W/oot-home;;
  *) echo "build?"; exit 2;;
esac
export LD_LIBRARY_PATH=/opt/rocm-10.1/lib:/data/q27/ffmpeg-libs ROCR_VISIBLE_DEVICES=$([ $TP = 2 ] && echo $CARD,$CARD2 || echo $CARD)
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
Y=$O/$NAME.yaml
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
    embedding-placement: $EMB
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
t0=$(date +%s)
if [ $TP = 2 ]; then LK="flock $L/card$CARD.lock flock $L/card$CARD2.lock"; else LK="flock $L/card$CARD.lock"; fi
RADIANCE_HOME=$RH $LK flock -s $L/ram.lock $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
