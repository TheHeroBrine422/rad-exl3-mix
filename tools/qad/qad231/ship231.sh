#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# ship231.sh (VM) -- w231's code dir on box2: /data/q27/w231/code = a copy of the queue's code tree (/data/q27/queue/code) with this repo's
# tools/qad/qad, qad181, qad220, qad225, qad226, qad231 and qadq over it. The queue's own copy is not touched (installing is a separate step: deploy.sh).
K=$SSH_KEY; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $K -p $BOX2_PORT root@$BOX2_HOST"
D=$(dirname "$(readlink -f "$0")")/..
ssh $O 'set -e; [ -d /data/q27/w231/code/pipeline ] || { mkdir -p /data/q27/w231/code; cp -a /data/q27/queue/code/. /data/q27/w231/code/; }'
tar cf - --exclude=__pycache__ -C $D qad qad181 qad220 qad225 qad226 qad231 qadq | ssh $O 'tar xf - -C /data/q27/w231/code/tools/qad && chmod +x /data/q27/w231/code/tools/qad/qad231/*.sh /data/q27/w231/code/tools/qad/qadq/*.sh'
