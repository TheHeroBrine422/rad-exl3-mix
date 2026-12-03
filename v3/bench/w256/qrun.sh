#!/bin/bash
# w256 qrun.sh -- the restartable job queue on dad1: runs the first line of /data/w256/queue.txt not yet in queue.done (each line a shell
# command run from /data/w256), appends it to queue.done when it returns; polls for new lines every 15 s; stops when /data/w256/STOP exists.
cd /data/w256; touch queue.txt queue.done
while [ ! -e STOP ]; do
  L=$(awk 'FILENAME==ARGV[1]{d[$0]=1;next} !($0 in d) && NF && $0 !~ /^#/ {print; exit}' queue.done queue.txt)
  if [ -z "$L" ]; then sleep 15; continue; fi
  echo "$(date -u +%FT%TZ) START $L" >> logs/queue.log
  bash -c "$L" >> logs/queue.log 2>&1
  echo "$(date -u +%FT%TZ) END rc=$? $L" >> logs/queue.log
  echo "$L" >> queue.done
done
