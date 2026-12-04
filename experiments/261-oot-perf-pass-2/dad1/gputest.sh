#!/bin/bash
# w261 dad1 gputest.sh NAME -- the repo's GPU ctests (ctest -L gpu) and host ctests of /data/w261/build-NAME on dad1's 9070 XT (HIP 0), under /root/card0.lock.
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
W=/data/w261; N=$1; cd $W/build-$N || exit 1
flock /root/card0.lock ctest -L gpu --output-on-failure > $W/logs/gpu-$N.log 2>&1; echo "GPU rc=$?" >> $W/logs/gpu-$N.log
ctest -L host --output-on-failure > $W/logs/host-$N.log 2>&1; echo "HOST rc=$?" >> $W/logs/host-$N.log
grep -h "tests passed\|rc=" $W/logs/gpu-$N.log $W/logs/host-$N.log
