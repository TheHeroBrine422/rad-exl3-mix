#!/bin/bash
# w253 runspeed.sh LIST -- run bsrv.sh for each list line (see mkspeed.py); waits while the KLD runlist is running; skips rows with res/TAG.done or .fail (delete the .fail to retry).
cd /data/w253
while pgrep -x runlist.sh >/dev/null; do sleep 20; done
while read -r ENVV B TAG RAD EMB DF ML ARGS; do
  [ -z "$B" ] && continue
  [ -e res/$TAG.done ] && continue
  [ -e res/$TAG.fail ] && continue
  eval "env $ENVV ./bsrv.sh $B $TAG $RAD $EMB $DF $ML $ARGS"
done < $1
