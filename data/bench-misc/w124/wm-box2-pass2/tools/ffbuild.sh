#!/bin/bash
# ffbuild.sh -- w124 #164 scope 3 on box2: the image path needs a radiance with a media decoder, and box2's install is
# RAD_WITH_FFMPEG=OFF. A minimal shared FFmpeg (images: png / mjpeg / bmp / ppm / webp, swscale, swresample) from the
# official 7.1.1 release into /data/q27/w124/ff/inst, pkgconf in w124's own venv, then the frozen radiance source
# (/data/q27/rad/radiance, read only) configured RAD_WITH_FFMPEG=ON in /data/q27/w124/rad-ff/build, the `radiance`
# executable only (the plugins and kernels: the existing homes). CPU only, niced. Log /data/q27/w124/logs/ffbuild.log.
set -e
W=/data/q27/w124; F=$W/ff; V=$W/venv; RB=$W/rad-ff/build
exec >> $W/logs/ffbuild.log 2>&1
echo "$(date -u +%T) start"
mkdir -p $F && cd $F
if [ ! -f inst/lib/libavformat.so ]; then
  [ -f ffmpeg-7.1.1.tar.xz ] || curl -sfL --retry 3 -o ffmpeg-7.1.1.tar.xz https://ffmpeg.org/releases/ffmpeg-7.1.1.tar.xz
  rm -rf ffmpeg-7.1.1 && tar xf ffmpeg-7.1.1.tar.xz && cd ffmpeg-7.1.1
  ./configure --prefix=$F/inst --enable-shared --disable-static --disable-programs --disable-doc --disable-x86asm \
    --disable-autodetect --enable-zlib --disable-everything --enable-protocol=file,pipe \
    --enable-demuxer=image2,image2pipe,image_png_pipe,image_jpeg_pipe,image_bmp_pipe,image_ppm_pipe,image_webp_pipe \
    --enable-decoder=png,mjpeg,bmp,ppm,webp --enable-parser=png,mjpeg,bmp,webp --enable-swscale --enable-swresample
  nice -n 19 make -j 12 && make install
  cd $F
fi
echo "$(date -u +%T) ffmpeg ok: $(ls inst/lib/*.so | wc -l) libs"
[ -x $V/bin/pkgconf ] || { python3 -m venv $V && $V/bin/pip install -q pkgconf; }
export PKG_CONFIG_PATH=$F/inst/lib/pkgconfig
PC=$V/bin/pkgconf; $PC --modversion libavformat libavcodec libswscale libswresample libavutil
CM=/data/q27/venv/bin/cmake; NJ=/data/q27/venv/bin/ninja; RS=/data/q27/venv/lib/python3.14/site-packages/_rocm_sdk_devel
export ROCM_PATH=$RS PATH=$RS/bin:/data/q27/venv/bin:$PATH   # as /data/q27/tools/radbuild.sh
mkdir -p $RB
[ -f $RB/CMakeCache.txt ] || $CM -S /data/q27/rad/radiance -B $RB -G Ninja -DCMAKE_MAKE_PROGRAM=$NJ -DCMAKE_BUILD_TYPE=Release \
  -DRAD_GPU_TARGETS=gfx1201 -DRAD_HIPCC=$RS/bin/hipcc -DCMAKE_PREFIX_PATH=$RS -DRAD_WITH_FFMPEG=ON -DPKG_CONFIG_EXECUTABLE=$PC
grep -E "RAD_FFMPEG_FOUND|RAD_WITH_FFMPEG:" $RB/CMakeCache.txt
nice -n 19 $CM --build $RB --target radiance -j 16
ls -la $RB/bin/radiance
echo "$(date -u +%T) FFBUILD DONE"
