#!/bin/bash
# w271 s3cmp.sh -- box2: cmpJ.py (scored rows, per-document bootstrap) of every finished step-3 KL read against w261's reads of the same
# golden at 64-row launches: OFF = hd-qK-t64 (f16 verify rows), OLD = i8-qK-t64 (the 17-row switch). lo32 = only rates <= K4 on int8 rows
# (the per-rate rule's launches of 17 .. 32 rows), lo48 = rates <= K5 (33 .. 48 rows), new / newr = the 3-tier rule at 64-row launches (old /
# rebased base), offr = switch off on the rebased base. Prints the pooled lines only (no per-document lines) -> scores/cmp3-*.json.
cd /data/q27/w271; G=/data/q27/queue/slices/golden-jc228; P=/data/q27/venv/bin/python; O=/data/q27/w261/scores
for k in 5 6; do for a in lo32 lo48 new newr offr; do
  b=scores/$a-q$k-t64.json.rows; [ -s $b ] || continue
  $P cmpJ.py $G $O/hd-q$k-t64.json.rows $b --label "$k.00 off -> $a" --json scores/cmp3-off-$a-q$k.json 2>&1 | grep -v "worst:\|slice" | cut -c1-260
  [ $a = offr ] || $P cmpJ.py $G $O/i8-q$k-t64.json.rows $b --label "$k.00 old -> $a" --json scores/cmp3-old-$a-q$k.json 2>&1 | grep -v "worst:\|slice" | cut -c1-260
done
$P cmpJ.py $G $O/hd-q$k-t64.json.rows $O/i8-q$k-t64.json.rows --label "$k.00 off -> old (w261)" 2>&1 | grep -v "worst:\|slice" | cut -c1-260
done
