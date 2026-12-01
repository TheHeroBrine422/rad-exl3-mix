#!/bin/bash
# one-off (w247): stop the G2p12-25 driver once it reaches smoke A (a duplicate of G2-40 smoke: same trainer + flags); exact PIDs only
while ! grep -q "smokeA:" /data/q27/w247/G2p12-25.out; do kill -0 4147602 2>/dev/null || exit 0; sleep 5; done
sleep 3
C=$(ps -o pid= --ppid 4147602 | tr "\n" " ")
echo "$(date +%T) killing driver 4147602 children $C" >> /data/q27/w247/stopsmoke247.log
kill $C 4147602
