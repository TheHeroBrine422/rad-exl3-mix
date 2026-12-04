#!/bin/bash
# w261 build-main.sh NAME -- full oot build (all plugins + tests) of /data/q27/w261/src-NAME via the repo's install.sh against the stock
# 2.4.1 SDK (/data/w253/sdk, w253's) -> /data/q27/w261/home-NAME. box2: ROCm 10.1 in /opt/rocm.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w261; N=$1; cd $W/src-$N || exit 1
nice -n 5 ./install.sh --prefix /data/w253/sdk --home $W/home-$N --gpu-targets gfx1201 --jobs ${J:-16} --build-dir $W/build-$N > $W/logs/build-$N.log 2>&1
echo INSTALL_SH_RC=$? >> $W/logs/build-$N.log
