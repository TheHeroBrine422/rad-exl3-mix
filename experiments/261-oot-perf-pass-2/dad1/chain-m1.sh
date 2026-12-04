#!/bin/bash
# w261 dad1 chain-m1.sh -- MoE wide-unit experiment: m1 (int8 prefill units of 8 / 4 tiles) vs m0 (the same source at the old 4 / 2), built,
# tested (test_moe default + --mode i8, ctests), benched (test_moe --bench auto, 2 rounds interleaved). Log logs/chain-m1.out.
cd /data/w261
./bvar.sh m1 && ./bvar.sh m0 "-DEXL3I_MOE_I8_MT=4 -DEXL3I_MOE_I8_GU_MT=2" || exit 1
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
for mode in auto i8; do
  flock /root/card0.lock build-m1/plugins/exl3i/test_moe build-m1/radiance_home/kernels/exl3i.so --mode $mode > logs/moe-m1-$mode.log 2>&1; echo "test_moe m1 $mode rc=$? $(tail -n 1 logs/moe-m1-$mode.log)"
done
./gputest.sh m1
./kvgpr.sh m1 "exl3i_moe_mad_int.hip.o" "exl3i_moe_i8_kernel<RateInt<(3|5), 0>, 2, (1, 8|2, 4|1, 4|2, 2), false, false, R4dUnch" | cut -c1-160
./moebench.sh mw 2 "m0 m1" auto
echo CHAIN_DONE
