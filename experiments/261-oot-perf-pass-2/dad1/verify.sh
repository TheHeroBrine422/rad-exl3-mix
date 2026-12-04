#!/bin/bash
# w261 dad1 verify.sh NAME -- dad1 (RX 9070 XT, HIP 0, /root/card0.lock; the box2 script with dad1 paths): the repo's tools/verify_oot.sh on /data/w261/src-NAME (full + per-plugin isolated builds against the stock
# 2.4.1 SDK /data/w256/sdk, host tests, rad-info --plugins, rad-schemas, the chained-kernel scalar audit), then on card $CARD (default 3, its
# lock) the full build's GPU ctests and, alone, test_ks / test_aq with libr4d.so (the producer stages ctest skips) / test_rerank (full, not
# --quick). Logs logs/verify-NAME.log, logs/verify-gpu-NAME.log, logs/verify-x-NAME.log; one summary line each in logs/verify-NAME.sum.

export PATH=/opt/rocm/bin:/opt/rocm/lib/llvm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/opt/rocm/lib:/data/w256/sdk/lib
W=/data/w261; N=$1; S=$W/logs/verify-$N.sum; : > $S; cd $W/src-$N || exit 1
JOBS=${J:-8} nice -n 5 ./tools/verify_oot.sh /data/w256/sdk $W/verify-$N -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DEXL3_OOT_GFX12_TARGETS=gfx1201 > $W/logs/verify-$N.log 2>&1
echo "verify_oot.sh rc=$? | $(grep -c 'tests passed, 0 tests failed' $W/logs/verify-$N.log) ctest runs all-pass | $(grep -ih 'ALL OOT CHECKS\|disagree\|chain.*audit\|bad' $W/logs/verify-$N.log | tail -n 4 | tr '\n' ';' | cut -c1-400)" >> $S
J=${J:-8} python3 -B tools/chain_scalar_audit_oot.py $W/verify-$N/full $W/verify-$N/chain-audit2 --check > $W/logs/verify-audit-$N.log 2>&1
echo "chain_scalar_audit_oot.py --check rc=$? | $(tail -n 2 $W/logs/verify-audit-$N.log | tr '\n' ';' | cut -c1-300)" >> $S
export ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
cd $W/verify-$N/full && flock /root/card0.lock ctest -L gpu --output-on-failure > $W/logs/verify-gpu-$N.log 2>&1
echo "GPU ctests rc=$? | $(grep 'tests passed' $W/logs/verify-gpu-$N.log)" >> $S
X=$W/verify-$N/full/plugins/exl3i; SO=$W/verify-$N/full/radiance_home/kernels/exl3i.so; : > $W/logs/verify-x-$N.log
for t in "test_ks $SO" "test_aq $SO /data/w256/sdk/share/radiance/kernels/libr4d.so" "test_rerank $SO"; do
  set -- $t; flock /root/card0.lock $X/"$@" > $W/logs/verify-x-$N-$1.log 2>&1
  echo "$1 rc=$? | $(tail -n 1 $W/logs/verify-x-$N-$1.log | cut -c1-160)" >> $S
done
echo VERIFY_DONE >> $S
