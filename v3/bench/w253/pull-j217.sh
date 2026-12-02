#!/bin/bash
# w253: resume-copy golden-j217/top.bin box2 -> dad1 through the VM (the tunnel is slow: ~1 MB/s). Restartable by offset.
SSHB="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1"
TOTAL=733159424
while :; do
  have=$(/workspace/rad-local/bin/ssh-dad1.sh 'stat -c %s /data/w253/slices/golden-j217/top.bin' 2>/dev/null)
  [ -n "$have" ] || { sleep 20; continue; }
  [ "$have" -ge $TOTAL ] && { echo "complete $have"; break; }
  echo "resume at $have $(date)"
  $SSHB "tail -c +$((have+1)) /data/q27/w217/slices/golden-j217/top.bin" | /workspace/rad-local/bin/ssh-dad1.sh 'cat >> /data/w253/slices/golden-j217/top.bin'
  sleep 5
done
