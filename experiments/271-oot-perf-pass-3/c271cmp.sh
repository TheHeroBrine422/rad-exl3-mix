#!/bin/bash
# w271c c271cmp.sh -- box2: cmpJ.py (scored rows, per-document bootstrap) of the kernel-options reads (list-c271-c2.txt): the automatic
# choice (build k, no environment) against the rebased head with the old environment switch (build r: KTQI_INT8_VERIFY=1 at 4.00 / 5.00,
# unset at 6.00) -- must be byte-identical -- and the r reads against w261's reads of the same arm on radiance 2.4.1 (i8 = switch on,
# hd = off). Pooled lines only -> scores/cmp271c-*.json.
cd /data/q27/w271; G=/data/q27/queue/slices/golden-jc228; P=/data/q27/venv/bin/python; O=/data/q27/w261/scores
for a in "ko-q4 re1-q4 i8-q4" "ko-q6 re0-q6 hd-q6" "ko-q5 re1-q5 i8-q5"; do
  set -- $a
  [ -s scores/$1-t64.json.rows ] && [ -s scores/$2-t64.json.rows ] &&
    $P cmpJ.py $G scores/$2-t64.json.rows scores/$1-t64.json.rows --label "$2 (env) -> $1 (auto)" --json scores/cmp271c-$1.json 2>&1 | grep -v "worst:\|slice" | cut -c1-260
  [ -s scores/$2-t64.json.rows ] &&
    $P cmpJ.py $G $O/$3-t64.json.rows scores/$2-t64.json.rows --label "w261 $3 (2.4.1) -> $2 (2.5.0, e6bd56b)" --json scores/cmp271c-$2.json 2>&1 | grep -v "worst:\|slice" | cut -c1-260
done
