#!/bin/bash
# pub31.sh CARD SPEC... (box2) -- report-only public-corpus reads (user 12-02: never used to select or tune) of V3 vs V3.1 at the
# same settings with today's queue engine (qenv.sh box2: RB / RH / RLIBS), so the pair is like for like. (The V3 README's public
# numbers came from the retired w201/rad21 build; the V3 re-read here also checks that the engine change moves nothing.)
# SPEC = v3:<variant>:<size> | v31:<variant>:<size>, variant = vram | host-emb, size like 2.00.
# Settings = pub208.sh's: TP1, bf16 KV, 262144 ctx (32768 fallback, marked .short), one sequence; host-emb files serve the
# token table from RAM (embedding-placement ram, as every JV31 / JX31 read); vram files keep it on the card (placement vram).
# Output /data/q27/v31rel/public/<ver>-<variant>-<size>.json(.rows), log beside it; summary lines in /data/q27/v31rel/pub31.log.
# Restartable (skips finished reads). Stop: touch /data/q27/v31rel/STOP-pub.
set -u
Q=/data/q27; R=$Q/v31rel; G=$Q/challenge/golden/public; C=$1; shift; mkdir -p $R/public
source $Q/queue/code/tools/qad/qadq/qenv.sh box2
file() {  # file VER VARIANT SIZE
  case $1:$2 in v3:vram) echo $Q/rel-v3-vram/vram/qwen3.8-27b-exl3-v3-${3}bpw.rad;; v3:*) echo $Q/queue/rel/$2/qwen3.8-27b-exl3-v3-${3}bpw.rad;;
    v31:*) echo $R/$2/qwen3.8-27b-exl3-v3.1-${3}bpw.rad;; esac; }  # V3 vram: downloaded from HF (12-02)
run() {  # run NAME RAD PLACEMENT CTX
  local o=$R/public/$1 y=$R/public/$1-$4.yaml
  cat > $y <<YEOF
memory:
  host-headroom-mib: 8192
models:
  $1:
    model: $(readlink -f $2)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: $4
    max-num-seqs: 1
    embedding-placement: $3
    kld-ref: $G
    kld-out: $o.json.part
YEOF
  flock $Q/locks/card$C.lock flock -s $Q/locks/ram.lock env LD_LIBRARY_PATH="$RLIBS" RADIANCE_HOME=$RH $(GPUENV $C) \
    $RB --config $y > $o-$4.log 2>&1 && [ -s $o.json.part ] && mv $o.json.part.rows $o.json.rows && mv $o.json.part $o.json
}
for SP in "$@"; do
  [ -f $R/STOP-pub ] && exit 0
  IFS=: read VER VAR SZ <<< "$SP"; N=$VER-$VAR-$SZ; [ -f $R/public/$N.json ] && continue
  RAD=$(file $VER $VAR $SZ); while [ ! -f "$RAD" ]; do [ -f $R/STOP-pub ] && exit 0; sleep 60; done   # wait for downloads
  PL=ram; [ $VAR = vram ] && PL=vram   # vram files' tables are exl3i (tied-head reads): radiance refuses 'ram' for them
  t0=$(date +%s); run $N $RAD $PL 262144 || { run $N $RAD $PL 32768 && touch $R/public/$N.short; }
  echo "$(date -u +%H:%M:%S) public $N card $C $([ -f $R/public/$N.short ] && echo SHORT) $(( $(date +%s) - t0 )) s $([ -s $R/public/$N.json ] && echo ok || echo FAIL)" >> $R/pub31.log
done
