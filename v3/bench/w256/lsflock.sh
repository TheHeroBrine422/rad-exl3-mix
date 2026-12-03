#!/bin/bash
# lsflock.sh -- list flock / bench.sh processes on dad1 with their arguments (no killing; kill by PID in a separate call)
for p in $(pgrep -x flock) $(pgrep -f '^/bin/bash ./bench.sh'); do echo "$p $(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-200)"; done
