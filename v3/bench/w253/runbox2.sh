#!/bin/bash
# w253 runbox2.sh LIST -- box2 jobs without waiting in the queue's way: each job polls the card locks with flock -n every 45 s (cards 3 2 1 0; a pair for TP=2),
# then runs on the first free card (score-box2.sh / bsrv-box2.sh take the lock themselves: a lost race with the queue just waits for the lock, seconds to the end of that job).
# LIST line: DONEFILE|COMMAND (COMMAND run from /data/w253 with CARD / CARD2 set; skipped when DONEFILE exists and is non-empty). '#' lines ignored.
cd /data/w253
L=/data/q27/locks
freecard() { for c in 3 2 1 0; do flock -n $L/card$c.lock -c true && { echo $c; return; }; done; return 1; }
freepair() { for p in "3 2" "1 0" "3 1" "2 0" "3 0" "2 1"; do set -- $p; flock -n $L/card$1.lock -c "flock -n $L/card$2.lock -c true" && { echo $p; return; }; done; return 1; }
while IFS= read -r line; do
  case "$line" in ""|\#*) continue;; esac
  done_f=${line%%|*}; cmd=${line#*|}
  [ -s "$done_f" ] && continue
  tp=1; case "$cmd" in *TP=2*) tp=2;; esac
  while :; do
    if [ $tp = 2 ]; then c=$(freepair) && { c1=${c% *}; c2=${c#* }; break; }; else c1=$(freecard) && { c2=2; break; }; fi
    sleep 45
  done
  echo "$(date -u +%T) card $c1 $c2: $cmd"
  eval "CARD=$c1 CARD2=$c2 $cmd"
done < $1
