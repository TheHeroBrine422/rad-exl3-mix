#!/bin/bash
# w253: ours' plugins (qc-exl3-v3 9a20d9be: exl3quant, qwen35_exl3, exl3i) built standalone on dad1 against /data/w253/ours-rb (build-ours.sh), as box2's tools/plugbuild.sh does
# -> /data/w253/ours-rb-home (= ours-rb/share/radiance + the plugin .so files)
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm
W=/data/w253; S=$W/src-ours; P=$W/ours-rb; B=$W/build-ours-plug; H=$W/ours-rb-home
mkdir -p $B
for p in exl3quant qwen35_exl3 exl3i; do
  cmake -S $S/plugin/$p -B $B/$p -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$P -DRAD_GPU_TARGETS=gfx1201 > $B/$p.log 2>&1 && nice -n 19 cmake --build $B/$p -j3 >> $B/$p.log 2>&1; echo "$p rc=$?"
done
rm -rf $H; cp -a $P/share/radiance $H
for f in $(find $B -path '*radiance_home/*' -name '*.so'); do d=$(basename $(dirname $f)); [ -d $H/$d ] && cp $f $H/$d/; done
ls -la $H/kernels/exl3i.so $H/architectures/qwen35_exl3.so
