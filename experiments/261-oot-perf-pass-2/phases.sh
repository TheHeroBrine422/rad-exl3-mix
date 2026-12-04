#!/bin/bash
# w261 phases.sh GROUP.. -- runs groups of speed lists in order; a GROUP is list names joined by '+', run in parallel (one runner a card set),
# e.g. phases.sh list-b1-c3.txt+list-b1-c2.txt list-b2-tp2.txt. Restartable (rows skip by res/TAG.done). Log logs/phases.log.
cd /data/q27/w261
for g in "$@"; do
  echo "$(date -u +%FT%TZ) GROUP $g" >> logs/phases.log
  for l in ${g//+/ }; do ./runspeed.sh $l >> logs/run-$l.log 2>&1 & done
  wait
done
echo "$(date -u +%FT%TZ) PHASES DONE $*" >> logs/phases.log
