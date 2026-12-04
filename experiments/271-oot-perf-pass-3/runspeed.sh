#!/bin/bash
# w271 runspeed.sh LIST -- bsrv.sh for each line "ENV BUILD TAG RAD EMB DF ML BENCHARGS" (ENV = comma-separated VAR=VALUE, e.g. CARD=2,NSEQ=2,TP=1);
# skips rows with res/TAG.done or .fail. Stops when /data/q27/w271/STOP-<listname> exists. One runner per card set.
cd /data/q27/w271
while read -r ENVV B TAG RAD EMB DF ML ARGS; do
  [ -z "$B" ] && continue; [[ $ENVV == \#* ]] && continue
  [ -e STOP-$(basename $1) ] && { echo stopped; break; }
  [ -e res/$TAG.done ] && continue
  [ -e res/$TAG.fail ] && continue
  eval "env ${ENVV//,/ } ./bsrv.sh $B $TAG $RAD $EMB $DF $ML $ARGS"
done < $1
echo "LIST DONE $1"
