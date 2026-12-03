#!/bin/bash
# w256c aqtest.sh NAME -- test_aq with libr4d.so (the producer stages and the residual add, which ctest skips) under the card lock
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib:/data/w256/sdk/lib
W=/data/w256; N=$1
flock /root/card0.lock $W/build-$N/plugins/exl3i/test_aq $W/build-$N/radiance_home/kernels/exl3i.so $W/sdk/share/radiance/kernels/libr4d.so > $W/logs/testaq-$N.log 2>&1
tail -n 2 $W/logs/testaq-$N.log
