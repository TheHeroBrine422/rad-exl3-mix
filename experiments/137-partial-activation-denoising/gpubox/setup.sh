#!/bin/bash
# setup.sh -- #137's 0.8B inputs rebuilt on gpubox (the 4070's copies are out of reach): model (reflink of w106's HF
# download), goldens g08-fit1 / g08-search2 / g08-search3 (docs.py: the ledger's / more.sh's documents, mkgold.py), the
# calib input Hessians (hcollect.py, setup08.sh's recipe) and C18's H_out dy (collect.py, yaqaFact7.sh's recipe). Every
# unit is skipped by its output, written as .part then renamed; GPU units hold card0.lock then ram.lock (shared).
SNAP=$(dirname "$(dirname "$(readlink -f "$0")")"); . $SNAP/gpubox/env.sh
cd $B/tmp 2>/dev/null || { mkdir -p $B/tmp; cd $B/tmp; }
log() { echo "$(date -u +%T) $*" | tee -a $B/setup.txt; }
card() { ( exec 9>$CARD_LOCK; flock 9; exec 8>$RAM_LOCK; flock -s 8; "$@" ); }
if [ ! -f $M/.done ]; then rm -rf $M.part; cp -r --reflink=auto /data/w106/model $M.part && rm -rf $M && mv $M.part $M &&
  touch $M/.done && log "model: $(sha256sum $M/model.safetensors-00001-of-00001.safetensors | cut -c1-16)" || { log "MODEL FAIL"; exit 1; }; fi
[ -f $B/docs/search3.txt ] || $PY -I $SNAP/gpubox/docs.py $META $POOLS $SNAP/gpubox/ledger-docs.json $B/docs >> $B/setup.txt || exit 1
gold() { local g=$1; [ -f $g/kld.json ] && return 0; rm -rf $g
  card $PY $P/mkgold.py $M $META $g $(cat $B/docs/$2.txt) > $g.log 2>&1
  [ -f $g/kld.json ] && log "$(basename $g): $(tr "\r" "\n" < $g.log | tail -n 1)" || { log "GOLD FAIL $(basename $g)"; return 1; }; }
gold $F fit1 || exit 1
[ -f $B/check_score.txt ] || { card $PY $P/check_score.py $M $F /data/challenge/tools/score.py 4 > $B/check_score.txt 2>&1
  log "check_score fit1: $(tail -n 2 $B/check_score.txt | tr '\n' ' ')"; }
gold $GS2 search2 || exit 1
gold $GS3 search3 || exit 1
if [ ! -f $H/.done ]; then rm -rf $H $H.part; mkdir -p $(dirname $H)   # hcollect.py writes H.part, renamed at the end
  card $PY $P/hcollect.py $M $META $H --layers 0-23 --head > $B/h08.log 2>&1
  [ $(ls $H/*.safetensors 2>/dev/null | wc -l) = 97 ] || { log "HCOLLECT FAIL ($(ls $H 2>/dev/null | wc -l) files)"; exit 1; }
  touch $H/.done; log "h08: $(tr '\r' '\n' < $B/h08.log | grep -E 'DONE|peak' | tail -n 2 | tr '\n' ' ')"; fi
CD=$(dirname $C18)
if [ ! -f $CD/.done ]; then W=$B/c08work; mkdir -p $W/challenge/golden; ln -sfn $META $W/challenge/golden/calib
  card env RXM_WORK=$W RXM_CKPT=$M YAQA_POOLS=$POOLS YAQA_FP32=1 YAQA_DIAG=1 YAQA_DIAG_EXTRA=1 YAQA_SEED=0 \
    YAQA_SNAP=128,256,512,1024 YAQA_SAVE_EVERY=64 $PY $C/experiments/033-yaqa-output-hessians/yaqa/collect.py $CD 1024 2048 >> $B/c18.log 2>&1
  grep -q "^DONE" $B/c18.log && [ -f $C18/model.language_model.layers.23.mlp.down_proj.safetensors ] || { log "C18 COLLECT FAIL"; exit 1; }
  touch $CD/.done; log "c18: $(grep '^DONE' $B/c18.log | tail -n 1)"; fi
log "SETUP DONE"
