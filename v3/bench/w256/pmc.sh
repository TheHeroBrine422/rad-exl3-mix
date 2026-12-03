#!/bin/bash
cd /data/w256; export PATH=/opt/rocm/bin:$PATH ROCR_VISIBLE_DEVICES=0 HIP_VISIBLE_DEVICES=0
for b in ks64b exph; do for set in "GL2C_HIT_sum GL2C_MISS_sum SQC_ICACHE_MISSES" "MeanOccupancyPerCU" "GL2C_EA_RDREQ_sum GL2C_EA_WRREQ_sum"; do
  tag=$(echo $set | cut -c1-12 | tr -d " "); rm -rf rp/pmc-$b-$tag
  flock /root/card0.lock rocprofv3 --pmc $set -d rp/pmc-$b-$tag -o out -- build-$b/plugins/exl3i/bench_twopass build-$b/radiance_home/kernels/exl3i.so --rate 2 --modes a8 --m 64 --shapes down --reps 5 --ksplit 2 > /dev/null 2>&1
  python3 - rp/pmc-$b-$tag/out_results.db $b "$set" <<'PY'
import sqlite3, sys, statistics as st
c=sqlite3.connect(sys.argv[1]); b=sys.argv[2]
tabs=[r[0] for r in c.execute("select name from sqlite_master")]
pmc=[t for t in tabs if t.startswith("rocpd_pmc_event")]
names=dict(c.execute("select id, display_name from rocpd_info_kernel_symbol"))
info=[t for t in tabs if t.startswith("rocpd_info_pmc")]
pn={}
if info:
    cols=[r[1] for r in c.execute(f"pragma table_info({info[0]})")]
    for r in c.execute(f"select * from {info[0]}"):
        d=dict(zip(cols,r)); pn[d['id']]=d.get('name') or d.get('symbol')
cols=[r[1] for r in c.execute(f"pragma table_info({pmc[0]})")]
disp=dict((r[0],r[1]) for r in c.execute("select id, kernel_id from rocpd_kernel_dispatch"))
acc={}
for r in c.execute(f"select * from {pmc[0]}"):
    d=dict(zip(cols,r)); k=names.get(disp.get(d['event_id'], -1),'?') if 'event_id' in d else '?'
    key=(k[:60], pn.get(d.get('pmc_id'),d.get('pmc_id')))
    acc.setdefault(key,[]).append(d.get('value'))
for k,v in acc.items():
    if 'gemm_nt' in k[0] or '?' in k[0]: print(b, k, len(v), st.median(v))
PY
done; done
