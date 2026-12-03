#!/usr/bin/env python3
"""mkjobs_h.py -- Hessian collection of the 0.8B in 16 interleaved doc shards (a crash loses one shard, not the lot) + the sum."""
import json
E = "/data/q27/w250/stage/code/proxy2b/exp/w250-fmt"; P = "/data/q27/w250/stage/code/proxy2b"; D = "/data/q27/w250/data/h08"
n = len(json.load(open("/workspace/data-ext/radiance-data-4070/g08-search1/kld.json"))["docs"]) and 4789
NS = 16
for i in range(NS):
    ids = ",".join(str(j) for j in range(i, n, NS))
    print(f"hs{i}\t[ -d {D}/shards/s{i} ] || python {P}/hcollect.py $W06_CKPT $W06_CAL {D}/shards/s{i} --layers 0-23 --head --only {ids}")
wait = " ".join(f"while [ ! -d {D}/shards/s{i} ]; do sleep 15; done;" for i in range(NS))
print(f"hsum\t{wait} [ -d {D}/calib ] || python {E}/hsum.py {D}/calib " + " ".join(f"{D}/shards/s{i}" for i in range(NS)))
