#!/bin/bash
# w271 moebench.sh TAG ROUNDS "N1 N2" ["VARIANT=ENV .."] [MODES] -- the repo's test_moe --bench (routed-expert shapes, 1 .. 2048 tokens) of each
# build's exl3i.so, interleaved round robin, on box2 card $CARD (default 3) under its lock -> bench/TAG-NAME-VARIANT-MODE-rR.txt.
# VARIANTS: space-separated NAME=ENVSTRING (ENVSTRING: comma-separated VAR=VALUE, '-' none), e.g. "two=- one=EXL3I_MOE_PLANE_MB=0";
# default "d=-". MODES default "auto". BARGS: extra test_moe arguments (e.g. "--shapes Gemma --tokens 256,2048"). Each output starts with
# the card's use % / VRAM before the run (the idle check).
CARD=${CARD:-3}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w271; TAG=$1 R=$2 NS=$3 VARS=${4:-d=-} MODES=${5:-auto}; mkdir -p $W/bench
for r in $(seq 1 $R); do for n in $NS; do for v in $VARS; do for mode in $MODES; do
  vn=${v%%=*}; ve=${v#*=}; [ "$ve" = - ] && ve=""
  o=$W/bench/$TAG-$n-$vn-$mode-r$r.txt; [ -s $o ] && continue
  flock /data/q27/locks/card$CARD.lock bash -c "echo \"idle check: \$(rocm-smi -d $((3 - CARD)) --showuse --showmeminfo vram | grep -E 'GPU use|Used' | sed 's/.*: //' | tr '\n' ' ')\"; env ${ve//,/ } $W/build-$n/plugins/exl3i/test_moe $W/build-$n/radiance_home/kernels/exl3i.so --bench --mode $mode ${BARGS:-}" > $o.part 2>&1 && mv $o.part $o
done; done; done; done
echo "MOEBENCH DONE $TAG"
