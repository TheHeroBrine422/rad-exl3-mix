#!/bin/bash
# w261 dad1/dput.sh FILE.. -- copy harness files (from this dad1/ directory) to dad1 /data/w261/
cd "$(dirname "$0")" && tar c "$@" | /workspace/rad-local/bin/ssh-dad1.sh "mkdir -p /data/w261 && tar x -C /data/w261 && echo put $*"
