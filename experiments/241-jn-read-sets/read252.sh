#!/bin/bash
# read252.sh CARD SPEC... (box2) -- w252: report-only reads of V3 vs V3.1 (host-emb AND vram files) on the JN sets, modelled on pub31.sh (same engine / settings / locks, restartable).
# SPEC = <ver>:<variant>:<size>:<set>   ver = v3 | v31, variant = host-emb | vram, size like 2.00, set = calib | gap | ood  (golden QROOT/slices/golden-jn<set>)
# Settings = pub31.sh's / qscore.sh's: TP1, bf16 KV, one sequence, embedding-placement ram for host-emb files (the token table is served from RAM, as every JV31 / JX31 read; placement moves the table, not its values) and vram for vram files (radiance refuses ram for them, pub31v.sh),
# max-model-len = the set's longest document + 64 rounded up to 256 (floor 4096). The card lock (then the shared ram lock) is taken per read, so the queue's dispatchers and the lead's pub31 / vram31 loops share the card.
# Several loops (one per card) can run the same SPEC list: the card lock is taken first (blocking), then the next unfinished read is claimed with mkdir W/claims/<name> (the claim of a dead pid is cleared);
# a read whose inputs are missing (V3 vram file still downloading, golden still recording) is skipped until they exist. A failed read (rc != 0) leaves no .json and is retried by the loop.
# Output /data/q27/w252/reads/JN<set>-<ver>-<variant>-<size>.json(.rows) (+ .log, .yaml); one summary line per read in /data/q27/w252/reads.log. Stop: touch /data/q27/w252/STOP-reads.
set -u
Q=/data/q27; W=$Q/w252; O=$W/reads; C=$1; shift; mkdir -p $O $W/claims
source $Q/queue/code/tools/qad/qadq/qenv.sh box2
file() {  # file VER VARIANT SIZE
  case $1:$2 in v3:vram) echo $Q/rel-v3-vram/vram/qwen3.8-27b-exl3-v3-${3}bpw.rad;; v3:*) echo $Q/queue/rel/$2/qwen3.8-27b-exl3-v3-${3}bpw.rad;;
    v31:*) echo $Q/v31rel/$2/qwen3.8-27b-exl3-v3.1-${3}bpw.rad;; esac; }
mml() {  # mml SET -> max-model-len from the golden's longest document
  $Q/venv/bin/python -I -c "import json,sys; m=json.load(open('$Q/queue/slices/golden-jn$1/kld.json')); print(max(4096,(max(d['tokens'] for d in m['docs'])+64+255)//256*256))"; }
SPECS=("$@")
# claim_next: the first SPEC that is not finished, not claimed by a live loop and whose inputs exist; prints "SPEC NAME" and leaves its claim (called with the card lock held)
claim_next() {
  for SP in "${SPECS[@]}"; do
    IFS=: read VER VAR SZ SET <<< "$SP"; N=JN$SET-$VER-$VAR-$SZ; [ -f $O/$N.json ] && continue
    RAD=$(file $VER $VAR $SZ); G=$Q/queue/slices/golden-jn$SET; [ -f "$RAD" ] && [ -f $G/.done ] || continue
    if [ -d $W/claims/$N ]; then p=$(cat $W/claims/$N/pid 2>/dev/null); if [ -n "$p" ] && kill -0 $p 2>/dev/null; then continue; fi; rm -rf $W/claims/$N; fi
    mkdir $W/claims/$N 2>/dev/null || continue; echo $$ > $W/claims/$N/pid; echo "$SP"; return 0
  done; return 1
}
pending() {  # any SPEC unfinished and not being read by a live loop (inputs present or not)?
  for SP in "${SPECS[@]}"; do IFS=: read VER VAR SZ SET <<< "$SP"; N=JN$SET-$VER-$VAR-$SZ; [ -f $O/$N.json ] && continue
    p=$(cat $W/claims/$N/pid 2>/dev/null); if [ -n "$p" ] && kill -0 $p 2>/dev/null; then continue; fi; return 0; done; return 1; }
ready() {  # a SPEC that could be claimed now (unfinished, not claimed by a live loop, inputs present)? looked at WITHOUT the card lock, so waiting loops never touch the lock
  for SP in "${SPECS[@]}"; do
    IFS=: read VER VAR SZ SET <<< "$SP"; N=JN$SET-$VER-$VAR-$SZ; [ -f $O/$N.json ] && continue
    RAD=$(file $VER $VAR $SZ); G=$Q/queue/slices/golden-jn$SET; [ -f "$RAD" ] && [ -f $G/.done ] || continue
    p=$(cat $W/claims/$N/pid 2>/dev/null); if [ -n "$p" ] && kill -0 $p 2>/dev/null; then continue; fi; return 0
  done; return 1; }
idle=0
while pending; do
  [ -f $W/STOP-reads ] && exit 0
  ready || { idle=$((idle+1)); [ $idle -gt 2000 ] && exit 0; sleep 30; continue; }
  eval "exec {lk}>$(CARDLOCK $C)"; flock $lk                     # the card first (blocking), then the work is chosen: another card's loop never waits behind this one's lock
  SP=$(claim_next) || { exec {lk}>&-; idle=$((idle+1)); [ $idle -gt 600 ] && exit 0; sleep 30; continue; }       # nothing ready (inputs still being recorded / downloaded): look again in 30 s
  idle=0
  IFS=: read VER VAR SZ SET <<< "$SP"; N=JN$SET-$VER-$VAR-$SZ; RAD=$(file $VER $VAR $SZ); G=$Q/queue/slices/golden-jn$SET
  M=$(mml $SET); y=$O/$N.yaml; PL=ram; [ $VAR = vram ] && PL=vram     # vram files' tables are exl3i (tied-head reads): radiance refuses ram for them (pub31v.sh)
  cat > $y <<YEOF
memory:
  host-headroom-mib: 8192
models:
  $N:
    model: $(readlink -f $RAD)
    tp: 1
    kv-cache-dtype: bf16
    max-model-len: $M
    max-num-seqs: 1
    embedding-placement: $PL
    kld-ref: $G
    kld-out: $O/$N.json.part
YEOF
  t0=$(date +%s)
  flock -s $Q/locks/ram.lock env LD_LIBRARY_PATH="$RLIBS" RADIANCE_HOME=$RH $(GPUENV $C) $RB --config $y > $O/$N.log 2>&1
  rc=$?
  if [ $rc -eq 0 ] && [ -s $O/$N.json.part ]; then mv $O/$N.json.part.rows $O/$N.json.rows; mv $O/$N.json.part $O/$N.json; fi
  echo "$(date -u +%H:%M:%S) $N card $C rc $rc mml $M $(( $(date +%s) - t0 )) s $(grep -o '"kld": [0-9.e-]*' $O/$N.json 2>/dev/null | head -1)" >> $W/reads.log
  rm -rf $W/claims/$N; exec {lk}>&-
  [ $rc -ne 0 ] && sleep 20
done
