#!/bin/bash
# wm5.sh -- w124 #164 scope addition 2 (AQ, producer activation quant) on box2: whole-model check + e2e prefill.
# AQ serves exl3i a8g128 weights only, so the packs set act a8g128 on all 336 trunk weights (exl3.act.<weight>, as w92's
# radmix act lines): K4A = k4.125 trunk + bf16 head, K25A = k2.625, K65A = k6.25. Restartable: units skip when their
# output exists. Log /data/q27/w124/logs/wm5.log.
#   packs (conv.lock + ram.lock exclusive, --no-error)
#   one card session (the first free card lock 3, 0, 1, 2; ram.lock shared):
#     prefill KLD on golden-search27c-c-cut13: K4A frozen, dev2 AQ off (QWEN35_EXL3_AQ=0), dev2 AQ on; K25A / K65A dev2
#     off / on. Expected: the off / on rows identical (the planes are byte for byte the unfused path's).
#     server (12288 x 8): ask.sh ctx8k (text sanity + 3 x 8k prefill tok/s) and dstep C 1 short; server (40960 x 1): 3 x
#     32k prefill tok/s -- K4A frozen / dev2 off / dev2 on interleaved, 2 rounds; K4 (act f16) dev2 once (A8 vs f16 e2e);
#     K25A / K65A off / on once.
W=/data/q27/w124; Q=/data/q27; RAD=$Q/rad/install/bin/radiance; CONV=$Q/rad/install/bin/rad-convert
HF=$Q/rad/home; HD=$W/home-dev2; G=$W/gold/golden-search27c-c-cut13
P=$W/packs5; R=$W/res5; L=$Q/locks; LV=$Q/ladder
mkdir -p $P $R $W/logs $W/recipes
ulimit -n 65536
exec >> $W/logs/wm5.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start (pid $$)"

for n in K4A:k4.125 K25A:k2.625 K65A:k6.25 K4:k4.125; do
  t=${n%%:*}; k=${n#*:}
  [ -f $W/recipes/$t.recipe ] || cp $LV/q27v3-144dd6e1-$k-i8/final.recipe $W/recipes/$t.recipe
done
# the 336 trunk weights' act keys (GDN: ssm_qkv / ssm_z / ssm_out; attention, every 4th layer from 3: attn_qg / _k / _v /
# attn_output; every layer ffn_gate_up / ffn_down)
ACTSET=()
for l in $(seq 0 63); do
  if [ $((l % 4)) = 3 ]; then ws="attn_qg attn_k attn_v attn_output"; else ws="ssm_qkv ssm_z ssm_out"; fi
  for w in $ws ffn_gate_up ffn_down; do ACTSET+=(--set "exl3.act.blk.$l.$w.weight=a8g128"); done
done
say "act keys: $((${#ACTSET[@]} / 2))"

pack() {   # pack NAME ACT(0/1)
  local n=$1 a=$2
  [ -f $P/$n.rad ] && return 0
  rm -f $P/$n.rad.part
  say "pack $n: waiting for conv.lock + ram.lock (exclusive)"
  ( flock -x 7; flock -x 6; say "pack $n: start"
    cd $Q && RADIANCE_HOME=$HF RADIANCE_HOST_DEVICES=1 nice -n 10 $CONV models/qwen38-27b-bf16 --recipe $W/recipes/$n.recipe \
      --set quantization_config.quant_method=exl3 $([ $a = 1 ] && echo "${ACTSET[@]}") --no-error -o $P/$n.rad.part \
      > $W/logs/pack5-$n.log 2>&1 && mv $P/$n.rad.part $P/$n.rad
    say "pack $n: rc $? $(ls -la $P/$n.rad 2>/dev/null | awk '{print $5}')"
  ) 7>$L/conv.lock 6>$L/ram.lock
}
kld() {   # kld TAG HOME PACK AQ(0/1)
  local t=$1 h=$2 m=$3 aq=$4
  [ -f $R/kld-$t.json ] && return 0
  [ -f $m ] || { say "kld $t: no pack"; return 0; }
  say "kld $t"
  QWEN35_EXL3_AQ=$aq ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h timeout 3600 $RAD --model $m --tp 1 --kv-cache-dtype bf16 \
    --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $R/kld-$t.json.part > $R/kld-$t.log 2>&1 \
    && mv $R/kld-$t.json.part.rows $R/kld-$t.json.rows && mv $R/kld-$t.json.part $R/kld-$t.json
  say "kld $t rc $? $(python3 -c "import json; j=json.load(open('$R/kld-$t.json'))['all']; print(j['kld']['mean'], j['top1_agreement'])" 2>/dev/null)"
}
up() {   # up TAG HOME PACK MAXLEN SEQS AQ
  local t=$1 h=$2 m=$3 ml=$4 ns=$5 aq=$6 i=0
  PORT=$((8124 + CARD))
  QWEN35_EXL3_AQ=$aq ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h $RAD --model $m --tp 1 --kv-cache-dtype bf16 --max-model-len $ml \
    --max-num-seqs $ns --host 127.0.0.1 --port $PORT > $R/serve-$t.log 2>&1 &
  SP=$!
  while [ $i -lt 900 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 2; i=$((i + 2)); kill -0 $SP 2>/dev/null || break; done
  curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null
}
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
serve() {   # serve TAG HOME PACK AQ: 8k prefill + text sanity + decode C 1 (server A); 32k prefill (server B)
  local t=$1 h=$2 m=$3 aq=$4
  [ -f $R/s-$t.done ] && return 0
  [ -f $m ] || { say "serve $t: no pack $m"; return 0; }
  say "serve $t"
  if up A-$t $h $m 12288 8 $aq; then
    bash $W/tools/ask.sh $PORT ctx8k > $R/ask-$t.txt 2>&1
    P=$PORT PROMPT=$W/prompts/short.txt LEVELS="1" bash $W/tools/dstep.sh > $R/dstep-$t-short.txt 2>&1
  else say "serve A $t: no health ($(grep -m1 '^E ' $R/serve-A-$t.log | cut -c1-160))"; down; return 0; fi
  down
  if up B-$t $h $m 40960 1 $aq; then
    bash $W/tools/ask.sh $PORT ctx32k prefill-only > $R/ask32-$t.txt 2>&1
    touch $R/s-$t.done
  else say "serve B $t: no health ($(grep -m1 '^E ' $R/serve-B-$t.log | cut -c1-160))"; fi
  down
}

session() {
  kld K4A-frozen $HF $P/K4A.rad 1; kld K4A-off $HD $P/K4A.rad 0; kld K4A-on $HD $P/K4A.rad 1
  for n in K25A K65A; do kld $n-off $HD $P/$n.rad 0; kld $n-on $HD $P/$n.rad 1; done
  for r in 1 2; do
    serve K4A-frozen-r$r $HF $P/K4A.rad 1; serve K4A-off-r$r $HD $P/K4A.rad 0; serve K4A-on-r$r $HD $P/K4A.rad 1
  done
  serve K4-f16 $HD $P/K4.rad 1
  for n in K25A K65A; do serve $n-off $HD $P/$n.rad 0; serve $n-on $HD $P/$n.rad 1; done
}

[ -d $HD ] || { say "no $HD (plugbuild-ds8.sh dev2 first)"; exit 1; }
pack K4A 1; pack K25A 1; pack K65A 1; pack K4 0
while :; do
  for c in 3 0 1 2; do
    exec 5>$L/card$c.lock
    if flock -n 5; then CARD=$c; break 2; fi
    exec 5>&-
  done
  sleep 30
done
exec 4>$L/ram.lock; flock -s 4
say "card $CARD + ram.lock shared"
session
exec 4>&- 5>&-
say "ALL DONE (card $CARD released)"
