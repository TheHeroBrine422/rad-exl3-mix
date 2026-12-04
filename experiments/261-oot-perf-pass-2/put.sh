#!/bin/bash
# w261 put.sh FILE.. -- copy harness files to box2 /data/q27/w261/ (plain ssh, tar over stdin; extracted aside and renamed in, so a running
# script keeps its old inode).
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1"
tar c "$@" | $S "mkdir -p /data/q27/w261/.put && cd /data/q27/w261 && rm -rf .put/* && tar x -C .put && cd .put && find . -type f | while read f; do mkdir -p ../\$(dirname \$f); mv -f \$f ../\$f; done && echo put $*"
