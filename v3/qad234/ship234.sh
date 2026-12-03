#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# ship rad-exl3-mix code needed by w234 to box2 /data/q27/w234/code
cd /workspace/rad-exl3-mix
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $SSH_KEY -p $BOX2_PORT"
rsync -a --exclude __pycache__ -e "$S" --relative v3/qad v3/qad181 v3/qad220 v3/qad223 v3/qad234 v3/qadq/swap222.py v3/qad214/rad214.py v3/qad214/swap214.py v3/qad226/jl226.py pipeline/rxq root@$BOX2_HOST:/data/q27/w234/code/
