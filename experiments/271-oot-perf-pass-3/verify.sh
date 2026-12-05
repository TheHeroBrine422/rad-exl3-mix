#!/bin/bash
# w271 verify.sh NAME -- box2: the repo's tools/verify_oot.sh on /data/q27/w271/src-NAME (full + per-plugin isolated builds against the stock
# SDK $SDK (default: the stock 2.5.0 SDK /data/q27/w271/sdk250; 2.4.1 = /data/w253/sdk; PLUG = the kernel plugin, ktqi since keptn's
# #80, exl3i before), host tests, rad-info --plugins, rad-schemas, the chained-kernel scalar audit), then on card $CARD (default 3, its
# lock) the full build's GPU ctests and, alone, test_ks / test_aq with libr4d.so (the producer stages ctest skips) / test_rerank (full, not
# --quick) / test_moe (default and --mode i8). Logs logs/verify-NAME.log, logs/verify-gpu-NAME.log, logs/verify-x-NAME.log; one summary line each in logs/verify-NAME.sum.
CARD=${CARD:-3}; SDK=${SDK:-/data/q27/w271/sdk250}; PLUG=${PLUG:-ktqi}
export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/q27/ffmpeg-libs:$SDK/lib
W=/data/q27/w271; N=$1; S=$W/logs/verify-$N.sum; : > $S; cd $W/src-$N || exit 1
# KTQNAMES=1 (w271c, keptn main e6bd56b): main installs ktqquant.so / *_ktq.so / ktqi.so and ships tools/ktq_recipe_check.py, but its
# tools/verify_oot.sh still expects the exl3 file names (step 3 fails on main itself; keptn's WP5 branch c2c1023 renames them). Run a
# renamed copy from tools-w271/ (its SRC is still this tree) and leave tools/ as is: a tools test compares tools/'s plugin lists.
VO=./tools/verify_oot.sh
if [ "${KTQNAMES:-0}" = 1 ]; then
  mkdir -p tools-w271; VO=./tools-w271/verify_oot.sh
  sed 's/exl3quant\.so/ktqquant.so/g;s/_exl3\.so/_ktq.so/g;s/exl3i\.so/ktqi.so/g;s/exl3i_|moe_exl3_|embed_exl3i/ktqi_|moe_ktq_|embed_ktqi/;s/exl3_recipe_check/ktq_recipe_check/g' \
    tools/verify_oot.sh > $VO; chmod +x $VO
fi
JOBS=${J:-12} nice -n 5 $VO $SDK $W/verify-$N -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 > $W/logs/verify-$N.log 2>&1
echo "verify_oot.sh rc=$? | $(grep -c 'tests passed, 0 tests failed' $W/logs/verify-$N.log) ctest runs all-pass | $(grep -ih 'ALL OOT CHECKS\|disagree\|chain.*audit\|bad' $W/logs/verify-$N.log | tail -n 4 | tr '\n' ';' | cut -c1-400)" >> $S
J=${J:-12} python3 -B tools/chain_scalar_audit_oot.py $W/verify-$N/full $W/verify-$N/chain-audit2 --check > $W/logs/verify-audit-$N.log 2>&1
echo "chain_scalar_audit_oot.py --check rc=$? | $(tail -n 2 $W/logs/verify-audit-$N.log | tr '\n' ';' | cut -c1-300)" >> $S
export ROCR_VISIBLE_DEVICES=$CARD
cd $W/verify-$N/full && flock /data/q27/locks/card$CARD.lock ctest -L gpu --output-on-failure > $W/logs/verify-gpu-$N.log 2>&1
echo "GPU ctests rc=$? | $(grep 'tests passed' $W/logs/verify-gpu-$N.log)" >> $S
X=$W/verify-$N/full/plugins/$PLUG; SO=$W/verify-$N/full/radiance_home/kernels/$PLUG.so; : > $W/logs/verify-x-$N.log
# test_aq's producer-stage oracle: the unfused rmsnorm / silu_mul / mul / add_rmsnorm rows (libgeneric.so since radiance 2.5.0, libr4d.so before)
R4=$SDK/share/radiance/kernels/libgeneric.so; [ -f $R4 ] || R4=$SDK/share/radiance/kernels/libr4d.so
for t in "test_ks $SO" "test_aq $SO $R4" "test_rerank $SO" "test_moe $SO" "test_moe $SO --mode i8"; do
  set -- $t; L=$W/logs/verify-x-$N-$1${4:+-$4}.log; flock /data/q27/locks/card$CARD.lock $X/"$@" > $L 2>&1
  echo "$* rc=$? | $(tail -n 1 $L | cut -c1-160)" | sed "s|$W/||g" >> $S
done
echo VERIFY_DONE >> $S
