#!/bin/bash
# drive245.sh (w245 diagnostics, setsid nohup): take cards 0-3 in order (cards.log), then run one replay.
# Env: DIAG=name (default snap-fin25-704), RUNARGS="FIN25 2.50 2.5e-4 745", SNAPDIR, RUNROOT, EXTRA.
W=/data/q27/w245; D=$(dirname "$(readlink -f "$0")")
mkdir -p $W
say() { echo "$(TZ=America/Chicago date "+%m-%d %-I:%M:%S %p CST") $*" >> $W/cards.log; }
for c in 0 1 2 3; do eval "exec {fd}>/data/q27/locks/card$c.lock"; say "waiting for card $c"; flock $fd; say "took card $c"; done
say "BEGIN DIAG=${DIAG:-snap-fin25-704} RUNARGS=${RUNARGS:-FIN25 2.50 2.5e-4 745} SNAPDIR=${SNAPDIR:-$W/snap-FIN25-704} EXTRA=${EXTRA:-}"
RUNS245=${RUNROOT:-$W/diag} W245_SNAP=${SNAPDIR-$W/snap-FIN25-704} W245_EXTRA="${EXTRA:-}" bash $D/run245.sh ${RUNARGS:-FIN25 2.50 2.5e-4 745}
r=$?
say "END DIAG=${DIAG:-snap-fin25-704} rc=$r"
say "released cards 0-3"
exit $r
