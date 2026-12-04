#!/bin/bash
# w261 dad1 chain-fa.sh -- IQR item: the fused A8 GEMM's decode hook fetching a supertile ahead (fa1) vs not (fa0 = the same tree with
# -DEXL3I_A8D_FETCH_AHEAD=0): builds, GPU ctests (test_twopass: fused == unfused bytes), VGPRs, bench_twopass a8 at M 129..2048, 2 rounds.
cd /data/w261
./bvar.sh fa1 && ./bvar.sh fa0 "-DEXL3I_A8D_FETCH_AHEAD=0" || exit 1
./gputest.sh fa1
./kvgpr.sh fa1 "exl3i_a8_prep.hip.o" "gemmd_kernel<RateInt<(2|6), 0>" | cut -c1-110; ./kvgpr.sh fa0 "exl3i_a8_prep.hip.o" "gemmd_kernel<RateInt<(2|6), 0>" | cut -c1-110
for k in 2 4 6; do ./bench.sh fak$k 2 "fa0 fa1" --rate $k --modes a8 --m 129,192,256,512,1024,2048 --cold; done
echo CHAIN_DONE
