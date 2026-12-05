#!/bin/bash
# w271 build-main.sh NAME -- full oot build (all plugins + tests) of /data/q27/w271/src-NAME via the repo's install.sh against the stock
# SDK $SDK (default the stock 2.5.0 SDK /data/q27/w271/sdk250, w271c; 2.4.1 = /data/w253/sdk, w253's) -> /data/q27/w271/home-NAME.
# box2: ROCm 10.1 in /opt/rocm.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w271; N=$1; SDK=${SDK:-/data/q27/w271/sdk250}; cd $W/src-$N || exit 1
nice -n 5 ./install.sh --prefix $SDK --home $W/home-$N --gpu-targets gfx1201 --jobs ${J:-16} --build-dir $W/build-$N > $W/logs/build-$N.log 2>&1
echo INSTALL_SH_RC=$? >> $W/logs/build-$N.log
