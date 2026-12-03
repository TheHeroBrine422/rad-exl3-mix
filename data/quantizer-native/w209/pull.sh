#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# pull.sh -- copy w209's raw results from box2:/data/q27/w209/out into this directory
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $SSH_KEY -p $BOX2_PORT"
cd "$(dirname "$0")" && rsync -a -e "$S" --include="*.jsonl" --include="old*-K*/" --include="old*-K*.log" --exclude="*.safetensors" --exclude="*.f32" --exclude="*.u16" --exclude="*.part" --exclude="debug/" --exclude="h-test*" --exclude="*.err" --exclude="h.tmp" --exclude="*.done" --exclude="cpuref.log" --exclude="prod.log" root@$BOX2_HOST:/data/q27/w209/out/ . < /dev/null
