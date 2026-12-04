#!/bin/bash
# w271 dad1/sync.sh NAME [REV|WT] -- copy the radiance-exl3-oot tree (git REV, default HEAD; WT = the working tree incl. uncommitted edits)
# to dad1 /data/w271/src-NAME, and the dad1 scripts next to it.
set -eu
N=$1; REV=${2:-HEAD}; R=${OOT:-/workspace/forks/radiance-exl3-oot}; D=$(cd "$(dirname "$0")" && pwd)
S="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -i /workspace/card_session_ed25519 -p 2240 root@192.168.1.9"
cd $R
if [ "$REV" = WT ]; then REV=$(git stash create); [ -z "$REV" ] && REV=HEAD; fi
git archive --format=tar $REV | $S "mkdir -p /data/w271 && rm -rf /data/w271/src-$N && mkdir -p /data/w271/src-$N && tar x -C /data/w271/src-$N && echo synced $N $(git rev-parse --short $REV)"
tar c -C $D bvar.sh moe.sh | $S "tar x -C /data/w271 && chmod +x /data/w271/*.sh"
