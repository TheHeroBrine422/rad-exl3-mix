#!/bin/bash
# w261 dad1/dsync.sh NAME [REV|WT] -- the radiance-exl3-oot tree (git REV, default HEAD; WT = working tree incl. uncommitted edits) -> dad1 /data/w261/src-NAME
set -eu
N=$1; REV=${2:-HEAD}; R=${OOT:-/workspace/forks/radiance-exl3-oot}; D=/workspace/rad-local/bin/ssh-dad1.sh
cd $R
if [ "$REV" = WT ]; then REV=$(git stash create); [ -z "$REV" ] && REV=HEAD; fi
git archive --format=tar $REV | $D "rm -rf /data/w261/src-$N && mkdir -p /data/w261/src-$N /data/w261/logs /data/w261/bench && tar x -C /data/w261/src-$N && echo synced $N $(git rev-parse --short $REV 2>/dev/null)"
