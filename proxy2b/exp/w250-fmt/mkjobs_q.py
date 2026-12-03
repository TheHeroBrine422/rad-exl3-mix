#!/usr/bin/env python3
"""mkjobs_q.py -- the uniform quant ladder jobs (stage 1). Prints job lines TAG<TAB>cmd."""
E=" /data/q27/w250/stage/code/proxy2b/exp/w250-fmt"
wait = "while [ ! -d /data/q27/w250/data/h08/calib ]; do sleep 30; done; "
groups = {"qA": "2,2.5,2.625", "qB": "3,3.5", "qC": "4,4.125,4.5", "qD": "5,6"}
for tag, ks in groups.items():
    first = ks.split(",")[0]
    print(f"{tag}\t{wait}[ -f /data/q27/w250/q/K{ks.split(',')[-1]}/wq/.done ] || bash{E}/quant.sh '/data/q27/w250/q/K{{K}}' {ks} && for k in {ks.replace(',', ' ')}; do touch /data/q27/w250/q/K$k/wq/.done; done")
