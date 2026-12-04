#!/bin/bash
# w261 i8kl.sh -- box2: cmpJ.py for every finished INT8 VERIFY KL pair (scores/hd-qK-tT vs scores/i8-qK-tT: the head's f16 verify rows vs
# EXL3I_INT8_VERIFY=1, full jc228, scored rows) -> scores/cmp-qK-tT.json + .txt; prints the pooled / quarter-slice lines (no per-document lines).
cd /data/q27/w261
for t in 64 128; do for k in 2 3 4 5 6; do
  a=scores/hd-q$k-t$t.json.rows; b=scores/i8-q$k-t$t.json.rows
  [ -s $a ] && [ -s $b ] || continue
  [ -s scores/cmp-q$k-t$t.txt ] || /data/q27/venv/bin/python cmpJ.py /data/q27/queue/slices/golden-jc228 $a $b --label "$k.00 T$t f16->i8" --json scores/cmp-q$k-t$t.json > scores/cmp-q$k-t$t.txt 2>&1
  grep -v "worst:" scores/cmp-q$k-t$t.txt | cut -c1-200
done; done
