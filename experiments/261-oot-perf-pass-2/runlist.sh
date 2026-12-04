#!/bin/bash
# w261 runlist.sh LIST -- score.sh for each "ENV BUILD NAME RAD EMB [MBT] [GOLDEN]" line (ENV comma-separated VAR=VALUE or '-'; skips finished).
cd /data/q27/w261
while read -r ENVV B N R E M G; do
  [ -z "$B" ] && continue; [[ $ENVV == \#* ]] && continue
  [ -s scores/$N.json ] && continue
  [ -e STOP-$(basename $1) ] && { echo stopped; break; }
  EV=""; [ "$ENVV" != - ] && EV="${ENVV//,/ }"
  eval "env $EV ./score.sh $B $N $R $E ${M:-0} ${G:-/data/q27/queue/slices/golden-jc228}"
done < $1
echo "LIST DONE $1"
