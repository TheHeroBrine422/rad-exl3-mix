#!/bin/bash
# Copyright 2026 Hero422. Licensed under the Apache License, Version 2.0 (see LICENSE).
# run186.sh ARM... -- #186 arms on ds8, one at a time: radmix (conv.lock + shared ram.lock, as run173) -> census ->
# ref.sh NAME (one free card, its own card lock) on the diagnostic golden -> delete the container once its rows exist.
# Restartable: an arm whose rows file exists is skipped; a failed arm stops the loop with its container kept.
# FULL="ARM ..." runs census without --fast (every byte of every weight checked against its donor / the base) for those
# arms. CHECK=1 does radmix + census only (no score; the container is deleted): a full check of an arm already scored.
# Run on ds8 from the VM:  nohup bash run186.sh pick uni ... < /dev/null > out/run186.log 2>&1 &
set -u
W=/data/q27/w163; BASE=/data/q27/srch183/base/base-T4.rad; RADMIX=/data/q27/w158/tools/radmix
CENSUS=/data/q27/w158/code/census.py; PY=/data/q27/venv/bin/python; REFSH=/data/q27/srch183/refs/ref.sh
GOLD=$W/gold/diag186; REFS=/data/q27/srch183/refs
mkdir -p $W/rad $W/logs
for ARM in "$@"; do
  NAME=w163-$ARM-diag186; MIX=$W/mixes/w163-$ARM.mix; RAD=$W/rad/w163-$ARM.rad
  if [ -z "${CHECK:-}" ] && [ -s $REFS/$NAME.json.rows ]; then echo "$(date -u +%T) $ARM skip (scored)"; continue; fi
  [ -s $MIX ] || { echo "$(date -u +%T) $ARM: no mix $MIX"; exit 1; }
  if [ ! -s $RAD ]; then
    rm -f $RAD.part
    echo "$(date -u +%T) $ARM radmix"
    flock /data/q27/locks/conv.lock flock -s /data/q27/locks/ram.lock nice -n 10 \
      $RADMIX $RAD.part $BASE $MIX > $W/logs/$ARM.radmix.log 2>&1 || { echo "$ARM radmix FAILED"; exit 1; }
    EMB=trellis; [ "$ARM" = E-bf16 ] && EMB='plain - bf16'
    FAST=--fast; case " ${FULL:-} " in *" $ARM "*) FAST=; CEN=-full;; *) CEN=;; esac
    $PY -I $CENSUS $RAD.part --mix $MIX --base $BASE $FAST --expect-act a8g128 --expect-emb "$EMB" --max-version 4 \
      > $W/logs/$ARM.census$CEN.txt 2>&1 || { echo "$ARM census FAILED (see logs/$ARM.census$CEN.txt)"; rm -f $RAD.part; exit 1; }
    if [ -n "$CEN" ]; then echo "$(date -u +%T) $ARM full census PASS"; fi
    if [ -n "${CHECK:-}" ]; then rm -f $RAD.part; echo "$(date -u +%T) $ARM check done (container deleted)"; continue; fi
    mv $RAD.part $RAD
  fi
  echo "$(date -u +%T) $ARM score"
  bash $REFSH $NAME $RAD $GOLD > $W/logs/$ARM.score.rc 2>&1; rc=$?
  if [ -s $REFS/$NAME.json.rows ]; then rm -f $RAD; echo "$(date -u +%T) $ARM done (rc $rc)"
  else echo "$(date -u +%T) $ARM score FAILED rc $rc (container kept)"; exit 1; fi
done
echo "$(date -u +%T) ALL-DONE"
