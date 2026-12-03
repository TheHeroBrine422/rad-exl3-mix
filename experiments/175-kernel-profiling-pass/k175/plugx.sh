#!/bin/bash
# plugx.sh SRC OUT [XFLAGS] -- exl3i alone from radiance tree SRC with ROCm 10.1's VOPD clang (as plugb.sh TC 10, against
# /data/q27/rad10-perf/install), extra HIP flags XFLAGS (e.g. -DEXL3I_ABLATE_DECODE=1); host tests run; OUT/pb/exl3i +
# OUT/home (b10d/home with this exl3i.so). Idempotent (OUT/pb/exl3i.ok). Log OUT/plugx.log. (w137, fractional-K decode)
S=$1; O=$2; XF=$3; Q=/data/q27; PB=$O/pb; H=$O/home
R=/opt/rocm-10.1; I=$Q/rad10-perf/install; export ROCM_PATH=$R HIP_PATH=$R PATH=$R/bin:$Q/venv/bin:$PATH
C=$Q/rad10/rocm-repeatable/lib/llvm/bin/clang++
mkdir -p $PB; exec >> $O/plugx.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start SRC $S XF '$XF'"
if [ ! -f $PB/exl3i.ok ]; then
  cmake -S $S/plugin/exl3i -B $PB/exl3i -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$I;$R" \
      -DRAD_GPU_TARGETS=gfx1201 -DRAD_HIPCC=$R/bin/hipcc -DCMAKE_HIP_COMPILER=$C -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R \
      "-DCMAKE_HIP_FLAGS=--rocm-path=$R $XF" -DRAD_HIP_VOPD_REPEATABLE=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON > $PB/exl3i.log 2>&1 \
    && nice -n 10 cmake --build $PB/exl3i -j ${J:-16} >> $PB/exl3i.log 2>&1 || { say "BUILD FAIL ($PB/exl3i.log)"; exit 1; }
  ctest --test-dir $PB/exl3i -L host --output-on-failure >> $PB/exl3i.log 2>&1 || { say "HOST TESTS FAIL"; exit 1; }
  say "built, host tests $(grep -c 'Test #.*Passed' $PB/exl3i.log) passed"; touch $PB/exl3i.ok
fi
rm -rf $H.part; cp -a $Q/w137/b10d/home $H.part; cp $PB/exl3i/radiance_home/kernels/exl3i.so $H.part/kernels/
rm -rf $H; mv $H.part $H; say "HOME READY $H"
