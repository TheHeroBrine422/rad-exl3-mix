#!/bin/bash
# drive239.sh  (w239, box2; setsid nohup) -- take the four card locks (order 0..3, blocking; logged to /data/q27/w239/cards.log), then the resume copies:
# FIN25 from step 696 to 745, FIN30 from 468 to 515 (each skipped once its run.log reaches the target), release. Restartable.
W=/data/q27/w239; D=$(dirname "$(readlink -f "$0")")
say() { echo "$(TZ=America/Chicago date '+%m-%d %-I:%M:%S %p CST') $*" >> $W/cards.log; }
for c in 0 1 2 3; do
  eval "exec {fd}>/data/q27/locks/card$c.lock"; say "waiting for card $c"; flock $fd; say "took card $c"
done
reached() { [ -e $W/runs/$1/run.log ] && grep -q "\"step\": $2," $W/runs/$1/run.log; }
reached FIN25 745 || bash $D/run239.sh FIN25 2.50 2.5e-4 745
reached FIN30 515 || bash $D/run239.sh FIN30 3.00 1e-4 515
say "released cards 0-3"
