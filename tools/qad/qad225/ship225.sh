#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# ship225.sh (VM) -- w225's code dir on box2: /data/q27/w225/code = a copy of the queue's code tree (/data/q27/queue/code, = repo HEAD's v3)
# with this repo's tools/qad/qad, tools/qad/qad220, tools/qad/qad225 over it. The queue's own copy is not touched (install = a separate step after G1).
K=$SSH_KEY; O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -i $K -p $BOX2_PORT root@$BOX2_HOST"
D=$(dirname "$(readlink -f "$0")")/..
ssh $O 'set -e; [ -d /data/q27/w225/code/pipeline ] || { mkdir -p /data/q27/w225/code; cp -a /data/q27/queue/code/. /data/q27/w225/code/; }'
tar cf - --exclude=__pycache__ -C $D qad qad220 qad225 | ssh $O 'tar xf - -C /data/q27/w225/code/tools/qad && chmod +x /data/q27/w225/code/tools/qad/qad225/*.sh'
