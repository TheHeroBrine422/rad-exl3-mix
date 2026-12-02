#!/bin/bash
# w253: resume-push FILE to box2 DEST through the VM (tunnel ~1 MB/s, drops): appends from the remote size until complete.
F=$1 DEST=$2
SSHB="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1"
TOTAL=$(stat -c %s $F)
while :; do
  have=$($SSHB "mkdir -p $(dirname $DEST); stat -c %s $DEST 2>/dev/null || echo 0" 2>/dev/null)
  [ -n "$have" ] || { sleep 20; continue; }
  [ "$have" -ge "$TOTAL" ] && { echo "complete $have"; break; }
  echo "resume at $have $(date)"
  tail -c +$((have+1)) $F | $SSHB "cat >> $DEST"
  sleep 5
done
