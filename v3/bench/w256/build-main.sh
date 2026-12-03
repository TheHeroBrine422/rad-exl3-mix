#!/bin/bash
# w256 build-main.sh NAME -- full oot build (all plugins + tests) of /data/w256/src-NAME via the repo's install.sh against the stock 2.4.1 SDK -> /data/w256/home-NAME.
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w256; N=$1; cd $W/src-$N || exit 1
nice -n 5 ./install.sh --prefix $W/sdk --home $W/home-$N --gpu-targets gfx1201 --jobs ${J:-8} --build-dir $W/build-$N > $W/logs/build-$N.log 2>&1
echo INSTALL_SH_RC=$? >> $W/logs/build-$N.log
