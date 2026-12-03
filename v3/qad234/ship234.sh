#!/bin/bash
# ship rad-exl3-mix code needed by w234 to box2 /data/q27/w234/code
cd /workspace/rad-exl3-mix
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i /workspace/card_session_ed25519 -p 2241"
rsync -a --exclude __pycache__ -e "$S" --relative v3/qad v3/qad181 v3/qad220 v3/qad223 v3/qad234 v3/qadq/swap222.py v3/qad214/rad214.py v3/qad214/swap214.py v3/qad226/jl226.py pipeline/rxq root@127.0.0.1:/data/q27/w234/code/
