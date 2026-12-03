#!/bin/bash
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
# run186-box2.sh ARM... -- #186 arms on box2 (cards 2 / 3 under their card locks, shared with w164), same steps as
# run186.sh (ds8): radmix (conv.lock + shared ram.lock) -> census (--fast) -> score on the diagnostic golden -> delete the
# .rad once its rows exist. Restartable: an arm whose rows file exists is skipped.
# Inputs on box2: mixfiles $W/mixes2 (= the ds8 mixes with pack paths rewritten to /data/q27/srch183/packs/), base,
# radmix /data/q27/srch183/tools/radmix, census /data/q27/srch183/census.py, golden $W/gold/diag186 (md5-equal to ds8).
# Scorer: ref-b2.sh here (= box2 /data/q27/srch183/refs/ref.sh with the output dir moved to $W/refs and CARDS="2 3").
# Names carry the suffix -b2 so box2 rows never overwrite ds8 rows. Equivalence check = the same arm's rows from both boxes.
# Run on box2:  nohup bash run186-box2.sh pick ATT-late ATT-19+ < /dev/null > /data/q27/w163/logs/run-b2.log 2>&1 &
set -u
W=/data/q27/w163; LOCKS=/data/q27/locks; BASE=/data/q27/srch183/base/base-T4.rad; RADMIX=/data/q27/srch183/tools/radmix
CENSUS=/data/q27/srch183/census.py; PY=/data/q27/venv/bin/python; REFSH=$W/code/ref-b2.sh
GOLD=$W/gold/diag186; REFS=$W/refs
mkdir -p $W/rad $W/logs $REFS
export CARDS="2 3"
for ARM in "$@"; do
  NAME=w163-$ARM-diag186-b2; MIX=$W/mixes2/w163-$ARM.mix; RAD=$W/rad/w163-$ARM.rad
  if [ -s $REFS/$NAME.json.rows ]; then echo "$(date -u +%T) $ARM skip (scored)"; continue; fi
  [ -s $MIX ] || { echo "$(date -u +%T) $ARM: no mix $MIX"; exit 1; }
  if [ ! -s $RAD ]; then
    rm -f $RAD.part
    echo "$(date -u +%T) $ARM radmix"
    flock $LOCKS/conv.lock flock -s $LOCKS/ram.lock nice -n 10 \
      $RADMIX $RAD.part $BASE $MIX > $W/logs/$ARM.radmix-b2.log 2>&1 || { echo "$ARM radmix FAILED"; exit 1; }
    $PY -I $CENSUS $RAD.part --mix $MIX --base $BASE --fast --expect-act a8g128 --expect-emb trellis --max-version 4 \
      > $W/logs/$ARM.census-b2.txt 2>&1 || { echo "$ARM census FAILED (see logs/$ARM.census-b2.txt)"; rm -f $RAD.part; exit 1; }
    mv $RAD.part $RAD
  fi
  echo "$(date -u +%T) $ARM score"
  bash $REFSH $NAME $RAD $GOLD > $W/logs/$ARM.score-b2.rc 2>&1; rc=$?
  if [ -s $REFS/$NAME.json.rows ]; then rm -f $RAD; echo "$(date -u +%T) $ARM done (rc $rc)"
  else echo "$(date -u +%T) $ARM score FAILED rc $rc"; exit 1; fi
done
echo "$(date -u +%T) ALL-DONE"
