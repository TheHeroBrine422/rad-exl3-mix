#!/bin/bash
# w271 qadd.sh 'COMMAND' .. -- append job lines to box2's queue.txt (qrun.sh)
for c in "$@"; do printf '%s\n' "$c"; done | ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1 'cat >> /data/q27/w271/queue.txt; wc -l < /data/q27/w271/queue.txt'
