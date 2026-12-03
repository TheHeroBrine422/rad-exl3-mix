#!/usr/bin/env python3
"""mkjobs_2b.py -- Qwen3.5-2B rebuild on box2: golden (same 173 docs), Hessians (16 shards + sum), uniform K2.5 base. Arms are queued by hand (the top two)."""
import json
E = "/data/q27/w250/stage/code/proxy2b/exp/w250-fmt"; P = "/data/q27/w250/stage/code/proxy2b"; W = "/data/q27/w250"
M2 = f"{W}/models/qwen35-2b"; D = f"{W}/data/h2b"; NS = 16; n = 4789
print(f"b2-gold\t[ -f {W}/data/g2b-search1/kld.json ] || python {P}/mkgold.py {M2} $W06_CAL {W}/data/g2b-search1 $(cat {E}/g08-search1.docs)")
for i in range(NS):
    ids = ",".join(str(j) for j in range(i, n, NS))
    print(f"b2-hs{i}\t[ -d {D}/shards/s{i} ] || python {P}/hcollect.py {M2} $W06_CAL {D}/shards/s{i} --layers 0-23 --head --only {ids}")
wait = " ".join(f"while [ ! -d {D}/shards/s{i} ]; do sleep 15; done;" for i in range(NS))
print(f"b2-hsum\t{wait} [ -d {D}/calib ] || python {E}/hsum.py {D}/calib " + " ".join(f"{D}/shards/s{i}" for i in range(NS)))
print(f"b2-q\twhile [ ! -d {D}/calib ]; do sleep 20; done; [ -f {W}/q2b/K2.5/wq/.done ] || (export W06_CKPT={M2} Q250_WORK={W}/q2bwork Q250_HESS={D}/calib; bash {E}/quant.sh '{W}/q2b/K{{K}}' 2.5) && touch {W}/q2b/K2.5/wq/.done")
