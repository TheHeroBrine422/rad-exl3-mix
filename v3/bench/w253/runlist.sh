#!/bin/bash
# w253 runlist.sh LIST -- run score.sh for each "BUILD NAME RAD EMB [GOLDEN]" line (skips finished; waits until dl.log says DONE for a file still downloading).
cd /data/w253
while read -r B N R E G; do
  [ -z "$B" ] && continue
  [ -s scores/$N.json ] && continue
  until grep -q "DONE ${R#rel/}" logs/dl.log; do sleep 30; done
  ./score.sh $B $N $R $E ${G:-/data/w253/slices/golden-jc228s4}
done < $1
