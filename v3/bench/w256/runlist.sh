#!/bin/bash
# w256 runlist.sh LIST -- score.sh for each "BUILD NAME RAD EMB [MBT] [GOLDEN]" line (skips finished).
cd /data/w256
while read -r B N R E M G; do
  [ -z "$B" ] && continue; [[ $B == \#* ]] && continue
  [ -s scores/$N.json ] && continue
  ./score.sh $B $N $R $E ${M:-0} ${G:-/data/w256/slices/golden-jc228s4}
done < $1
