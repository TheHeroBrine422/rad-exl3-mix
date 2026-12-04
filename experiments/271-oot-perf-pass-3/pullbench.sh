#!/bin/bash
# w271 pullbench.sh -- copy box2 /data/q27/w271/bench/*.txt (bench_twopass / test_moe --bench outputs) into data/w271/bench/
D=$(dirname "$0")/../../data/w271/bench; mkdir -p $D
/workspace/rad-local/bin/ssh-box2.sh 'cd /data/q27/w271/bench && tar c *.txt 2>/dev/null' | tar x -C $D 2>/dev/null; ls $D | wc -l
