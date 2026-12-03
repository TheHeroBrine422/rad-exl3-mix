#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# pull.sh -- copy box2's raw jsonl results into data/heph235/ (run on the VM)
SSHO="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $SSH_KEY -p $BOX2_PORT root@$BOX2_HOST"
D=/workspace/rad-exl3-mix/data/heph235; mkdir -p $D
$SSHO 'cd /data/q27/w235 && tar cf - out logs/*.done' | tar xf - -C $D
