#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# pull.sh -- copy the 11-21 kernel pass's raw results from box2:/data/q27/w209/out2 into this directory
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $SSH_KEY -p $BOX2_PORT"
cd "$(dirname "$0")" && rsync -a -e "$S" --include="*.jsonl" --include="old-K*/" --include="old-K*/proxy.jsonl" --include="old-K*/stamp.json" --include="old-K*.log" --exclude="*" root@$BOX2_HOST:/data/q27/w209/out2/ . < /dev/null
