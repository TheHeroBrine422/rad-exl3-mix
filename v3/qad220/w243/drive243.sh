#!/bin/bash
# drive243.sh (w243 diagnostics, setsid nohup): take cards 0-3 in order (cards.log), then run one replay.
# Env: DIAG=name (default snap-fin30-483), RUNARGS="FIN30 3.00 1e-4 515", SNAPDIR, RUNROOT, EXTRA.
W=/data/q27/w243; D=$(dirname "$(readlink -f "$0")")
say() { echo "$(TZ=America/Chicago date "+%m-%d %-I:%M:%S %p CST") $*" >> $W/cards.log; }
for c in 0 1 2 3; do eval "exec {fd}>/data/q27/locks/card$c.lock"; say "waiting for card $c"; flock $fd; say "took card $c"; done
say "BEGIN DIAG=${DIAG:-snap-fin30-483} RUNARGS=${RUNARGS:-FIN30 3.00 1e-4 515} SNAPDIR=${SNAPDIR:-$W/snap-FIN30-483} EXTRA=${EXTRA:-}"
RUNS243=${RUNROOT:-$W/diag} W243_SNAP=${SNAPDIR-$W/snap-FIN30-483} W243_EXTRA="${EXTRA:-}" bash $D/run243.sh ${RUNARGS:-FIN30 3.00 1e-4 515}
r=$?
say "END DIAG=${DIAG:-snap-fin30-483} rc=$r"
say "released cards 0-3"
exit $r
