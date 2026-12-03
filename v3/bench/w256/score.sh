#!/bin/bash
# w256 score.sh BUILD NAME RAD [EMB(ram|vram)] [MBT] [GOLDEN] -- one radiance --kld-ref read on dad1's 9070 XT (HIP 0), under /root/card0.lock.
# w253's settings (tp 1, bf16 KV, max-model-len 16448, max-num-seqs 1, A8 as stored); BUILD -> RADIANCE_HOME /data/w256/home-BUILD on the stock
# 2.4.1 binary. MBT (max-num-batched-tokens, default the engine's) caps a step's rows: 64 / 32 / 8 run the prefill through the decode / verify
# kernels (T 64 / 32 / 8 rows a launch) instead of the A8 path, so the KLD reads those paths' numerics. Output scores/NAME.json(.rows), .part then renamed.
set -u
BUILD=$1 NAME=$2 RAD=$3 EMB=${4:-ram} MBT=${5:-0} G=${6:-/data/w256/slices/golden-jc228s4}
W=/data/w256; O=$W/scores; mkdir -p $O
RB=$W/sdk/bin/radiance; RH=$W/home-$BUILD; [ -d $RH ] || { echo "no $RH"; exit 2; }
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
Y=$O/$NAME.yaml
MB=""; [ "$MBT" != 0 ] && MB="    max-num-batched-tokens: $MBT"
cat > $Y <<YEOF
memory:
  host-headroom-mib: 4096
models:
  $NAME:
    model: $(readlink -f $RAD)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 16448
    max-num-seqs: 1
$MB
    embedding-placement: $EMB
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
t0=$(date +%s)
RADIANCE_HOME=$RH flock /root/card0.lock $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
