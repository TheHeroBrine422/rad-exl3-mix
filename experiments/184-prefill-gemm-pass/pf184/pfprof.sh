#!/bin/bash
# pfprof.sh CARD N ROW... -- --profile-ops of N prefill-only 8k requests (w137's pq.py + ctx-8k prompt: four 2048-token
# chunks a request) on box2 card CARD under its lock + ram.lock shared; ROW = TAG=HOME=PACK[=ENV] (HOME "-": rad10-e157b's;
# ENV "K=V,K=V"; IQR rows get --num-speculative-tokens 0 via SARGS). w138's #176 server settings. Out res/prof/serve-profN-TAG.log;
# prof1 / prof5 differences: ../../175-kernel-profiling-pass/k175/profsum8k.py (w137, #175). Restartable. (#184, w160)
C=$1; N=$2; shift 2
Q=/data/q27; W=$Q/w160; R=$W/res/prof; L=$Q/locks; PORT=$((8670 + C)); I=$Q/rad10-e157b/install
mkdir -p $R; exec >> $W/res/pfprof.log 2>&1
say() { echo "$(date -u +%T) [card $C] $*"; }
for row in "$@"; do
  IFS='=' read -r tag H P EV <<< "$row"; [ "$H" = - ] && H=$Q/rad10-e157b/home; t=prof$N-$tag
  [ -f $R/$t.done ] && continue
  (
    flock 5; flock -s 6; ulimit -n 65536; say "$t: serve home $H pack $P env '$EV'"
    env ${EV//,/ } ROCR_VISIBLE_DEVICES=$C RADIANCE_HOME=$H $I/bin/radiance --model $P --tp 1 --kv-cache-dtype bf16 \
      --max-model-len 40960 --max-num-seqs 8 --host 127.0.0.1 --port $PORT --profile-ops $SARGS > $R/serve-$t.log 2>&1 &
    SP=$!; i=0
    while [ $i -lt 1200 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; i=$((i + 3)); kill -0 $SP 2>/dev/null || break; done
    if curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; then
      python3 -I $Q/w137/pq.py $PORT $Q/w137/prompts/ctx-8k.txt $N > $R/bench-$t.txt 2>&1
      kill -INT $SP; for j in $(seq 60); do kill -0 $SP 2>/dev/null || break; sleep 1; done; kill $SP 2>/dev/null; wait $SP 2>/dev/null
      grep -q 'per-op timing' $R/serve-$t.log && touch $R/$t.done
      say "$t: done ($(tail -n 1 $R/bench-$t.txt))"
    else kill $SP 2>/dev/null; wait $SP 2>/dev/null; say "$t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  ) 5>$L/card$C.lock 6>$L/ram.lock
done
