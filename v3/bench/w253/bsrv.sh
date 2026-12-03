#!/bin/bash
# w253 bsrv.sh BUILD TAG RAD EMB(ram|vram) DF(on|off) [MAXLEN] [BENCHARGS...] -- one speed row on dad1's 9070 XT (HIP 0 only), under /root/card0.lock for the whole row:
# radiance server (YAML: tp 1, bf16 KV, max-num-seqs 8, max-num-batched-tokens $MBT (2048), max-num-seqs $NSEQ (8), max-model-len MAXLEN default 16448, DFlash2 on = default drafter,
# off = num-speculative-tokens 0), bench53.py over the OpenAI API, rocm-smi sampler (power / sclk / temp every 2 s) -> res/TAG.{jsonl,smi.csv,serve.log}.
# Restartable: skipped when res/TAG.done exists. ours / oot as in score.sh.
set -u
W=/data/w253
if [ -z "${BSRV_LOCKED:-}" ]; then BSRV_LOCKED=1 exec flock /root/card0.lock "$0" "$@"; fi
BUILD=$1 TAG=$2 RAD=$3 EMB=$4 DF=$5 ML=${6:-16448}; shift; shift; shift; shift; shift; [ $# -gt 0 ] && shift
R=$W/res; mkdir -p $R; PORT=${PORT:-8253}
[ -e $R/$TAG.done ] && { echo "$TAG done"; exit 0; }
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
export PATH=/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin ROCM_PATH=/opt/rocm ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/rocm/lib RADIANCE_HOME=$RH
SPEC=""; [ "$DF" = off ] && SPEC="    num-speculative-tokens: 0"
[ "${PROF:-0}" = 1 ] && SPEC="$SPEC
    profile-ops: true"   # per-op device timing table at shutdown (bench with --dec1 0 --runs 1)
cat > $R/$TAG.yaml <<YEOF
memory:
  host-headroom-mib: 4096
server:
  host: 127.0.0.1
  port: $PORT
models:
  q:
    model: $(readlink -f $RAD)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: $ML
    max-num-seqs: ${NSEQ:-8}
    max-num-batched-tokens: ${MBT:-2048}
    embedding-placement: $EMB
$SPEC
YEOF
rm -f $R/$TAG.jsonl $R/$TAG.smi.csv
$RB --config $R/$TAG.yaml > $R/$TAG.serve.log 2>&1 &
SP=$!
ok=0; for i in $(seq 1 150); do
  kill -0 $SP 2>/dev/null || break
  curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && { ok=1; break; }; sleep 2; done
if [ $ok = 1 ]; then
  ( echo "t,$(rocm-smi -d 0 --showpower --showclocks --showtemp --csv | head -1)"; while :; do echo "$(date +%s),$(rocm-smi -d 0 --showpower --showclocks --showtemp --csv | tail -n +2 | head -1)"; sleep 2; done ) > $R/$TAG.smi.csv 2>/dev/null &
  MP=$!
  rocm-smi --showmeminfo vram | grep "GPU\[0\].*Used" > $R/$TAG.vram.txt
  if [ "${CLIENT:-bench}" = regress ]; then
    python3 -I $W/regress53.py --port $PORT --prompts $W/prompts --out $R/$TAG.regress.json --tag $TAG "$@" > $R/$TAG.bench.log 2>&1
  else
    python3 -I $W/bench53.py --port $PORT --prompts $W/prompts --out $R/$TAG.jsonl --tag $TAG --server-log $R/$TAG.serve.log \
     --meta "{\"build\":\"$BUILD\",\"rad\":\"$(basename $RAD)\",\"emb\":\"$EMB\",\"df\":\"$DF\"}" "$@" > $R/$TAG.bench.log 2>&1
  fi
  echo "bench rc=$?" >> $R/$TAG.bench.log
  rocm-smi --showmeminfo vram | grep "GPU\[0\].*Used" >> $R/$TAG.vram.txt
  kill $MP 2>/dev/null; touch $R/$TAG.done
else
  echo "no health: $(grep -m1 '^E ' $R/$TAG.serve.log | cut -c1-300)" > $R/$TAG.fail
fi
kill $SP 2>/dev/null; sleep 8; kill -9 $SP 2>/dev/null; wait $SP 2>/dev/null
echo "$TAG ok=$ok"
