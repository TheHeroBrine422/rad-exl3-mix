#!/bin/bash
# w261 pullbench.sh -- copy box2 /data/q27/w261/bench/*.txt (bench_twopass / test_moe --bench outputs) into data/w261/bench/
D=$(dirname "$0")/../../data/w261/bench; mkdir -p $D
/workspace/rad-local/bin/ssh-box2.sh 'cd /data/q27/w261/bench && tar c *.txt 2>/dev/null' | tar x -C $D 2>/dev/null; ls $D | wc -l
