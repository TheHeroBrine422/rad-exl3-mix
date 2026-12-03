#!/bin/bash
[ -f "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}" ] && . "${RAD_HOSTS_ENV:-/workspace/rad-local/hosts.env}"   # BOX2_HOST/PORT, ICEMAN_*, THOR_LAN_*, SSH_KEY (machine-local, not in git)
# w253: resume-push FILE to box2 DEST through the VM (tunnel ~1 MB/s, drops): appends from the remote size until complete.
F=$1 DEST=$2
SSHB="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -i $SSH_KEY -p $BOX2_PORT root@$BOX2_HOST"
TOTAL=$(stat -c %s $F)
while :; do
  have=$($SSHB "mkdir -p $(dirname $DEST); stat -c %s $DEST 2>/dev/null || echo 0" 2>/dev/null)
  [ -n "$have" ] || { sleep 20; continue; }
  [ "$have" -ge "$TOTAL" ] && { echo "complete $have"; break; }
  echo "resume at $have $(date)"
  tail -c +$((have+1)) $F | $SSHB "cat >> $DEST"
  sleep 5
done
