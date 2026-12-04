#!/bin/bash
# w261 dad1 chain-m2.sh -- MoE gate_up int8 prefill units: 4 tiles (m4, the candidate) vs 6 (m6) vs 8 (m8) vs the old 2 (m0); down stays at 4.
cd /data/w261
for n in 4 6 8; do rm -rf src-m$n; cp -r src-m4src src-m$n; ./bvar.sh m$n "-DEXL3I_MOE_I8_GU_MT=$n" || exit 1; done
./kvgpr.sh m8 "exl3i_moe_mad_int.hip.o" "exl3i_moe_i8_kernel<RateInt<(3|5), 0>, 2, 2, 8, false, false, R4dUnch" | cut -c1-160
./kvgpr.sh m6 "exl3i_moe_mad_int.hip.o" "exl3i_moe_i8_kernel<RateInt<(3|5), 0>, 2, 2, 6, false, false, R4dUnch" | cut -c1-160
./moebench.sh mx 2 "m0 m4 m6 m8" auto
echo CHAIN_DONE
