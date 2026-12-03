#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# deploy.sh (run on the VM) -- ship v3/qadq/ (this directory) to QROOT/code/v3/qadq on both machines. The base code tree (QROOT/code: eval, mix, pipeline, store, v3 = w221's, trainer qad220.py unchanged)
# was copied once from box2 /data/q27/w221/code. Idempotent.
K=$SSH_KEY; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $K"
D=$(dirname "$(readlink -f "$0")")
tar cf - -C $D/.. qadq | ssh $O -p $BOX2_PORT root@$BOX2_HOST 'mkdir -p /data/q27/queue/code/v3 && tar xf - -C /data/q27/queue/code/v3 && chmod +x /data/q27/queue/code/v3/qadq/*.sh' 
tar cf - -C $D/.. qadq | ssh $O -p $ICEMAN_PORT root@$ICEMAN_HOST 'mkdir -p /data/queue/code/v3 && tar xf - -C /data/queue/code/v3 && chmod +x /data/queue/code/v3/qadq/*.sh'
