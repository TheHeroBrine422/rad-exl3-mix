#!/bin/bash
# w271 hosttest.sh NAME -- box2, CPU only: host-only build (EXL3_BUILD_HIP=OFF) of /data/q27/w271/src-NAME against the stock SDK and its
# host ctests -> logs/host-NAME.log; prints the summary and any failing check lines.
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs
W=/data/q27/w271; N=$1; cd $W/src-$N || exit 1
cmake -S . -B $W/build-h-$N -G Ninja -DCMAKE_PREFIX_PATH=/data/w253/sdk -DCMAKE_BUILD_TYPE=Release -DEXL3_BUILD_HIP=OFF > $W/logs/hconf-$N.log 2>&1 || { echo CONF FAIL; tail -n 5 $W/logs/hconf-$N.log; exit 1; }
cmake --build $W/build-h-$N -j${J:-16} > $W/logs/hbuild-$N.log 2>&1 || { echo BUILD FAIL; grep -B2 -A8 "error" $W/logs/hbuild-$N.log | head -n 40; exit 1; }
cd $W/build-h-$N && ctest -L host --output-on-failure > $W/logs/host-$N.log 2>&1
echo "HOST $N rc=$? $(grep 'tests passed' $W/logs/host-$N.log)"; grep -h "FAIL\|R16 a8g128" $W/logs/host-$N.log | head -n 12
