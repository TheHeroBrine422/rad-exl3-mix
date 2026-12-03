#!/bin/bash
# w253 score.sh BUILD(ours|oot) NAME RAD [EMB(ram|vram)] [GOLDEN] -- one radiance --kld-ref read on dad1's 9070 XT (HIP 0, never the iGPU), under /root/card0.lock.
# Same settings as the queue's qscore.sh: tp 1, bf16 KV, max-model-len 16448, max-num-seqs 1, A8 as stored. host-emb files: embedding-placement ram;
# vram files: vram (radiance refuses ram when the quantized token table is also the tied head).
# ours = box2's w206 install (qc-exl3-v3 9a20d9be, core 2.1.0) copied to /data/w253/ours; oot = stock 2.4.1 (/data/w253/sdk) + oot plugins (/data/w253/oot-home).
# Output $W/scores/NAME.json(.rows) (written .part, renamed); skipped when present.
set -u
BUILD=$1 NAME=$2 RAD=$3 EMB=${4:-ram} G=${5:-/data/w253/slices/golden-jc228s4}
W=/data/w253; O=$W/scores; mkdir -p $O
case $BUILD in
  ours) RB=$W/ours/w206/install/bin/radiance; RH=$W/ours/w206/install/share/radiance;;
  oot)  RB=$W/sdk/bin/radiance; RH=$W/oot-home;;
  ours-rb) RB=$W/ours-rb/bin/radiance; RH=$W/ours-rb-home;;   # ours (9a20d9be) rebuilt on dad1 with dad1's ROCm 10.1 clang (build-ours.sh)
  oot-fix2) RB=$W/sdk/bin/radiance; RH=$W/oot-fix2-home;;   # fix + exl3i_gemm_nt_kernel's waves_per_eu attribute removed (build-fix2.sh)
  oot-fix) RB=$W/sdk/bin/radiance; RH=$W/oot-fix-home;;   # oot exl3i with both waves_per_eu findings reverted to ours' values (build-fix.sh)
  oot-pf5) RB=$W/sdk/bin/radiance; RH=$W/oot-pf5-home;;   # oot exl3i with the fused A8 prefill GEMM at waves_per_eu(6,6) (build-pf5.sh)
  oot-pfw) RB=$W/sdk/bin/radiance; RH=$W/oot-pfw-home;;   # oot exl3i, woff wrap reverted (build-var.sh)
  oot-pfu) RB=$W/sdk/bin/radiance; RH=$W/oot-pfu-home;;   # oot exl3i, uniform_ptr reverted (build-var.sh)
  oot-pfwu) RB=$W/sdk/bin/radiance; RH=$W/oot-pfwu-home;;   # oot exl3i, both reverted (build-var.sh)
  oot-wvo) RB=$W/sdk/bin/radiance; RH=$W/oot-wvo-home;;   # oot with the GEMV's weight-offset registers hoisted as in ours (build-wvo.sh)
  oot-both) RB=$W/sdk/bin/radiance; RH=$W/oot-both-home;;   # wvo hoisted and the waves_per_eu attribute removed (BOTH=1 build-wvo.sh)
  oot-wpe) RB=$W/sdk/bin/radiance; RH=$W/oot-wpe-home;;   # oot with exl3i_mad_gemv_kernel's amdgpu_waves_per_eu attribute removed (build-wpe.sh)
  oot-nc) RB=$W/sdk/bin/radiance; RH=$W/oot-nc-home;;   # oot with qwen35_exl3 chain_pays = RAD_CHAIN_SPEC (nochain.sh)
  *) echo "build?"; exit 2;;
esac
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib
[ -s $O/$NAME.json ] && { echo "$NAME done"; exit 0; }
Y=$O/$NAME.yaml
cat > $Y <<YEOF
memory:
  host-headroom-mib: 4096
models:
  $NAME:
    model: $(readlink -f $RAD)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: 16448
    max-num-seqs: 1
    embedding-placement: $EMB
    kld-ref: $G
    kld-out: $O/$NAME.json.part
YEOF
t0=$(date +%s)
RADIANCE_HOME=$RH flock /root/card0.lock $RB --config $Y > $O/$NAME.log 2>&1
rc=$?
if [ $rc -eq 0 ] && [ -s $O/$NAME.json.part ]; then mv $O/$NAME.json.part.rows $O/$NAME.json.rows; mv $O/$NAME.json.part $O/$NAME.json; fi
echo "$NAME rc=$rc $(( $(date +%s) - t0 )) s"; exit $rc
