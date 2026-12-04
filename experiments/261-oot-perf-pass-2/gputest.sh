#!/bin/bash
# w261 gputest.sh NAME -- the repo's GPU ctests (ctest -L gpu) and host ctests of /data/q27/w261/build-NAME on box2 card $CARD (default 3), under its lock.
CARD=${CARD:-3}
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=$CARD LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w261; N=$1; cd $W/build-$N || exit 1
flock /data/q27/locks/card$CARD.lock ctest -L gpu --output-on-failure > $W/logs/gpu-$N.log 2>&1; echo "GPU rc=$?" >> $W/logs/gpu-$N.log
ctest -L host --output-on-failure > $W/logs/host-$N.log 2>&1; echo "HOST rc=$?" >> $W/logs/host-$N.log
grep -h "tests passed\|rc=" $W/logs/gpu-$N.log $W/logs/host-$N.log
