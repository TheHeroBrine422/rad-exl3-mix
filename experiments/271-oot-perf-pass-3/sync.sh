#!/bin/bash
# w271 sync.sh NAME [REV|WT] -- copy the radiance-exl3-oot tree (git REV, default HEAD; WT = the working tree incl. uncommitted edits)
# to box2 /data/q27/w271/src-NAME (plain ssh: ssh-box2.sh eats stdin).
set -eu
N=$1; REV=${2:-HEAD}; R=${OOT:-/workspace/forks/radiance-exl3-oot}   # OOT=/workspace/forks/radiance-exl3-oot-pr: the PR worktree
S="ssh -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -i /workspace/card_session_ed25519 -p 2241 root@127.0.0.1"
cd $R
if [ "$REV" = WT ]; then REV=$(git stash create); [ -z "$REV" ] && REV=HEAD; fi
git archive --format=tar $REV | $S "rm -rf /data/q27/w271/src-$N && mkdir -p /data/q27/w271/src-$N && tar x -C /data/q27/w271/src-$N && echo $(git rev-parse --short $REV) > /data/q27/w271/src-$N/REV && echo synced $N $(git rev-parse --short $REV)"
