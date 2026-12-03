#!/bin/bash
# w253: oot with qwen35_exl3's chain_pays = RAD_CHAIN_SPEC (chained launches only while a drafter speculates; core 2.4.1's own default for plugins that do not claim ALWAYS) -> /data/w253/oot-nochain-home
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; rm -rf $W/src-oot-nc; cp -r $W/src-oot $W/src-oot-nc; cd $W/src-oot-nc
grep -n "RAD_CHAIN_ALWAYS" plugins/qwen35_exl3/qwen35_exl3.cpp
sed -i 's/out->chain_pays = RAD_CHAIN_ALWAYS;/out->chain_pays = RAD_CHAIN_SPEC;/' plugins/qwen35_exl3/qwen35_exl3.cpp
grep -n "chain_pays" plugins/qwen35_exl3/qwen35_exl3.cpp
cmake -S . -B $W/build-oot-nc -G Ninja -DCMAKE_PREFIX_PATH=$W/sdk -DCMAKE_BUILD_TYPE=Release -DRAD_PLUGIN_INSTALL_HOME=$W/oot-nc-plug \
  -DEXL3_BUILD_TESTS=OFF -DEXL3_BUILD_KERNELS=OFF -DEXL3_BUILD_QUANT=OFF -DEXL3_BUILD_BAILING=OFF -DEXL3_BUILD_NEMOTRONH=OFF -DEXL3_BUILD_HY4=OFF -DEXL3_BUILD_GEMMA4=OFF -DEXL3_BUILD_RICURSIVE=OFF -DEXL3_BUILD_QWEN35=ON > $W/logs/conf-nc.log 2>&1; echo CONF=$?
nice -n 19 cmake --build $W/build-oot-nc -j2 > $W/logs/build-nc.log 2>&1; echo BUILD=$?
find $W/build-oot-nc -name "qwen35_exl3.so"
