#!/bin/bash
# w261 dad1/dpull.sh -- copy dad1 /data/w261/bench/*.txt into data/w261/bench-dad1/ (bcmp.py reads it with BENCH=bench-dad1)
D=$(dirname "$0")/../../../data/w261/bench-dad1; mkdir -p $D
/workspace/rad-local/bin/ssh-dad1.sh 'cd /data/w261/bench && tar c *.txt 2>/dev/null' | tar x -C $D 2>/dev/null; ls $D | wc -l
