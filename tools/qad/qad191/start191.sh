#!/bin/bash
# start191.sh CARD... (w170, #191, box2) -- start the queue191.py worker of every CARD that has none running (after a
# box2 / container restart, or to add a card). Workers resume: finished jobs are skipped, runs restart from their state.
cd /data/q27/w170 && source env.sh
for c in "$@"; do
  if pgrep -f "queue191.py $c " > /dev/null; then echo "card $c: worker running"; continue; fi
  setsid nohup $PY $CODE/tools/qad/qad191/queue191.py $c $W/plan191.json > $W/q-worker$c.out 2>&1 < /dev/null &
  echo "card $c: worker started (pid $!)"
done
