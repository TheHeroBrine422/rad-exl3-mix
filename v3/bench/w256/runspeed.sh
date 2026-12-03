#!/bin/bash
# w256 runspeed.sh LIST -- bsrv.sh for each line "ENV BUILD TAG RAD EMB DF ML BENCHARGS" (w253's format); skips rows with res/TAG.done or .fail. PROF=1 lines: ENV may set it.
cd /data/w256
while read -r ENVV B TAG RAD EMB DF ML ARGS; do
  [ -z "$B" ] && continue; [[ $ENVV == \#* ]] && continue
  [ -e res/$TAG.done ] && continue
  [ -e res/$TAG.fail ] && continue
  eval "env ${ENVV//,/ } ./bsrv.sh $B $TAG $RAD $EMB $DF $ML $ARGS"
done < $1
