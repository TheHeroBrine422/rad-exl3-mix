#!/bin/bash
# e2.sh CARD PACK ROUND ROW=HOME... -- e2e on box2 card CARD (HIP index) under its lock + ram.lock shared: for each row a
# radiance server (rad10-perf install, RADIANCE_HOME=HOME; w138's #176 settings: --tp 1 --kv-cache-dtype bf16
# --max-model-len 40960 --max-num-seqs 8), w138's bench.py: ctx 8k (gen 32) warm 1 + 3 runs, ctx 0 (gen 256) warm 1 + 3
# runs -> res/e2/PACKNAME-ROW-rROUND.jsonl. Restartable (a finished unit is skipped). Log logs/e2.log. (w137, frac-K decode)
C=$1; P=$2; RD=$3; shift 3
Q=/data/q27; W=$Q/w137; R=$W/res/e2; T=$Q/w138/tools; L=$Q/locks; PORT=$((8370 + C)); I=$Q/rad10-perf/install
M=$Q/w138/packs/$P.rad
mkdir -p $R; exec >> $W/logs/e2.log 2>&1
say() { echo "$(date -u +%T) [card $C] $*"; }
for rh in "$@"; do
  row=${rh%%=*}; H=${rh#*=}; t=$P-$row-r$RD
  [ -f $R/$t.jsonl ] && continue
  (
    flock 5; flock -s 6; say "$t: serve home $H"
    ROCR_VISIBLE_DEVICES=$C RADIANCE_HOME=$H $I/bin/radiance --model $M --tp 1 --kv-cache-dtype bf16 \
      --max-model-len 40960 --max-num-seqs 8 --host 127.0.0.1 --port $PORT > $R/serve-$t.log 2>&1 &
    SP=$!; i=0
    while [ $i -lt 1200 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; i=$((i + 3)); kill -0 $SP 2>/dev/null || break; done
    if curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; then
      meta="{\"row\":\"$row\",\"home\":\"$H\",\"pack\":\"$P\",\"card_hip\":$C}"
      python3 -I $T/bench.py --port $PORT --prompts $W/prompts --out $R/$t.jsonl.part --tag $t --ctx 8k --warm 1 --runs 3 --gen 32 \
        --server-log $R/serve-$t.log --meta "$meta" > $R/bench-$t.txt 2>&1 &&
      python3 -I $T/bench.py --port $PORT --prompts $W/prompts --out $R/$t.jsonl.part --tag $t --ctx 0 --warm 1 --runs 3 --gen 256 \
        --server-log $R/serve-$t.log --meta "$meta" >> $R/bench-$t.txt 2>&1 && mv $R/$t.jsonl.part $R/$t.jsonl
      kill -INT $SP; for j in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill $SP 2>/dev/null; wait $SP 2>/dev/null
      say "$t: done ($(tail -n 1 $R/bench-$t.txt))"
    else kill $SP 2>/dev/null; wait $SP 2>/dev/null; say "$t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  ) 5>$L/card$C.lock 6>$L/ram.lock
done
