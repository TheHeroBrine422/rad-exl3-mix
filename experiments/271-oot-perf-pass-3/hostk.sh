#!/bin/bash
# w271c hostk.sh NAME -- box2: host-only build (no HIP) of src-NAME against the stock 2.5.0 SDK + its host ctests -> logs/host-NAME.log
# (a quick gate before the full builds).
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs:/data/q27/w271/sdk250/lib
W=/data/q27/w271; N=$1; cd $W/src-$N || exit 1
{ cmake -S . -B $W/build-h$N -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$W/sdk250 -DEXL3_BUILD_HIP=OFF &&
  nice -n 5 cmake --build $W/build-h$N -j${J:-8} && ctest --test-dir $W/build-h$N -L host --output-on-failure -j8; echo "HOSTK_RC=$?"; } > $W/logs/host-$N.log 2>&1
tail -n 4 $W/logs/host-$N.log
