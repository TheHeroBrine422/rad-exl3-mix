#!/bin/bash
# w256 sync.sh NAME [REV|WT] -- copy the radiance-exl3-oot tree (git REV, default HEAD; WT = the working tree incl. uncommitted edits) to dad1 /data/w256/src-NAME.
set -eu
N=$1; REV=${2:-HEAD}; R=/workspace/forks/radiance-exl3-oot; D=/workspace/rad-local/bin/ssh-dad1.sh
cd $R
if [ "$REV" = WT ]; then REV=$(git stash create); [ -z "$REV" ] && REV=HEAD; fi
git archive --format=tar $REV | $D "rm -rf /data/w256/src-$N && mkdir -p /data/w256/src-$N && tar x -C /data/w256/src-$N && echo synced $N $(git rev-parse --short $REV 2>/dev/null)"
