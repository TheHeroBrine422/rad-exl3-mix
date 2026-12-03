#!/bin/bash
# w256 verify.sh NAME -- the repo's tools/verify_oot.sh (full + per-plugin isolated builds against the stock 2.4.1 SDK, every host
# test, rad-info plugin loading, the chained-kernel scalar audit) on /data/w256/src-NAME, then the full build's GPU ctests.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w256; N=$1; cd $W/src-$N || exit 1
JOBS=${J:-12} nice -n 5 ./tools/verify_oot.sh $W/sdk $W/verify-$N -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 > $W/logs/verify-$N.log 2>&1
echo "VERIFY rc=$?" >> $W/logs/verify-$N.log
cd $W/verify-$N/full && ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 flock /root/card0.lock ctest -L gpu --output-on-failure > $W/logs/verify-gpu-$N.log 2>&1
echo "GPU rc=$?" >> $W/logs/verify-gpu-$N.log
