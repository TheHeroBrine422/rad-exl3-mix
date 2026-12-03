#!/bin/bash
# wm8.sh -- w124 #164 on box2 after wm7 (home-dev5 = a3799b5: media gated on the tower's weights; wm7's dev servers
# stopped at startup on it): the ladder finals copied from ds8 into /data/q27/w124/levels (box2's own were
# trimmed), so: AQ at K2.625 / K6.25 too, AQ's engagement shown (--profile-ops), and scope 3 (vision + DFlash2). One
# card, after wm7's ALL DONE. Restartable. Log /data/q27/w124/logs/wm8.log. Packs deleted once their units are done.
#   packs (conv.lock + ram.lock exclusive, --no-error, the recipes' src -> levels/): K25A, K65A (act a8g128 on the 336
#     trunk weights, home frozen); K4AV (K4A's recipe + the vision tower + incoai/Qwen3.8-27B-DFlash2 at IQR-V4 S's
#     encodings, home-dev4)
#   KLD (golden cut13): K25A / K65A frozen, dev4 AQ off, AQ on; K4AV dev4 on (= K4A's 0.07982 if the tower and the drafter
#     change nothing); K4A AQ on with --profile-ops (the exl3i_actq launches)
#   e2e prefill + decode C 1: K25A / K65A dev4 off / on (aqserve)
#   scope 3: REF (stock bf16, layer_offload with a 30 GB pinned host pool, ram.lock exclusive), OFF / ON (K4AV dev4, spec
#     off / on): 9 image + 8 text prompts x 64 greedy tokens, top-20 (dcmp vs REF; OFF vs ON: temp-0 identity), dstep +
#     /metrics; IQR's (wm7 res7) for the stock comparison
W=/data/q27/w124; Q=/data/q27; RAD=$Q/rad/install/bin/radiance; CONV=$Q/rad/install/bin/rad-convert; INFO=$Q/rad/install/bin/rad-info
HF=$Q/rad/home; HD=$W/home-dev5; P=$W/packs5; R=$W/res8; R7=$W/res7; L=$Q/locks; G=$W/gold/golden-search27c-c-cut13
BF=$Q/models/qwen38-27b-bf16; DF=$W/models/Qwen3.8-27B-DFlash2; LV=$W/levels
mkdir -p $R
ulimit -n 65536
exec >> $W/logs/wm8.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start (pid $$)"
while [ ! -d $HD ]; do sleep 30; done
for k in 4.125 2.625 6.25; do
  while [ ! -f $LV/q27v3-144dd6e1-k$k-i8/final/.copied ]; do sleep 60; done
done
say "levels copied"
for n in K4A K25A K65A; do
  sed "s|/data/q27/ladder/|$LV/|g" $W/recipes/$n.recipe > $W/recipes/${n}L.recipe
done
cat $W/recipes/K4AL.recipe - > $W/recipes/K4AV.recipe <<'EOF'
dflash.draft_head.weight rtn codes=u2 zero=u8 group=128 scale=f16 rule=search
dflash.fc.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_q.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_k.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_v.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_output.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.ffn_gate_up.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.ffn_down.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
EOF
ACTSET=()
for l in $(seq 0 63); do
  if [ $((l % 4)) = 3 ]; then ws="attn_qg attn_k attn_v attn_output"; else ws="ssm_qkv ssm_z ssm_out"; fi
  for w in $ws ffn_gate_up ffn_down; do ACTSET+=(--set "exl3.act.blk.$l.$w.weight=a8g128"); done
done
pack() {   # pack NAME HOME RECIPE [rad-convert args]
  local n=$1 h=$2 rc=$3; shift 3
  [ -f $P/$n.rad ] && return 0
  [ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -gt 130 ] || { say "pack $n: under 130 GB free, skipped"; return 1; }
  rm -f $P/$n.rad.part
  say "pack $n: waiting for conv.lock + ram.lock (exclusive)"
  ( flock -x 7; flock -x 6; say "pack $n: start"
    cd $Q && RADIANCE_HOME=$h RADIANCE_HOST_DEVICES=1 nice -n 10 $CONV models/qwen38-27b-bf16 --recipe $rc \
      --set quantization_config.quant_method=exl3 "${ACTSET[@]}" --no-error "$@" -o $P/$n.rad.part \
      > $W/logs/pack8-$n.log 2>&1 && mv $P/$n.rad.part $P/$n.rad
    say "pack $n: rc $? $(ls -la $P/$n.rad 2>/dev/null | awk '{print $5}')"
  ) 7>$L/conv.lock 6>$L/ram.lock
}
kld() {   # kld TAG HOME PACK AQ [radiance args]
  local t=$1 h=$2 m=$3 aq=$4; shift 4
  [ -f $R/kld-$t.json ] && return 0
  [ -f $m ] || { say "kld $t: no pack"; return 0; }
  say "kld $t"
  QWEN35_EXL3_AQ=$aq ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h timeout 1800 $RAD --model $m --tp 1 --kv-cache-dtype bf16 \
    --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $R/kld-$t.json.part "$@" > $R/kld-$t.log 2>&1 \
    && mv $R/kld-$t.json.part.rows $R/kld-$t.json.rows && mv $R/kld-$t.json.part $R/kld-$t.json
  say "kld $t rc $? $(python3 -c "import json; j=json.load(open('$R/kld-$t.json'))['all']; print(j['kld']['mean'], j['top1_agreement'])" 2>/dev/null)"
}
up() {   # up TAG HOME MODEL MAXLEN SEQS AQ [radiance args]
  local t=$1 h=$2 m=$3 ml=$4 ns=$5 aq=$6 i=0; shift 6
  PORT=$((8124 + CARD))
  QWEN35_EXL3_AQ=$aq ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h $RAD --model $m --tp 1 --kv-cache-dtype bf16 --max-model-len $ml \
    --max-num-seqs $ns --mm-max-patches 4096 --host 127.0.0.1 --port $PORT "$@" > $R/serve-$t.log 2>&1 &
  SP=$!
  while [ $i -lt 2400 ] && ! curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null; do sleep 3; i=$((i + 3)); kill -0 $SP 2>/dev/null || break; done
  curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null
}
down() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }
aqserve() {   # aqserve TAG HOME PACK AQ: 8k prefill + sanity + decode C 1 (A), 32k prefill (B)
  local t=$1 h=$2 m=$3 aq=$4
  [ -f $R/s-$t.done ] && return 0
  [ -f $m ] || { say "serve $t: no pack"; return 0; }
  say "serve $t"
  if up A-$t $h $m 12288 8 $aq; then
    bash $W/tools/ask.sh $PORT ctx8k > $R/ask-$t.txt 2>&1
    P=$PORT PROMPT=$W/prompts/short.txt LEVELS="1" bash $W/tools/dstep.sh > $R/dstep-$t-short.txt 2>&1
  else say "serve A $t: no health ($(grep -m1 '^E ' $R/serve-A-$t.log | cut -c1-200))"; down; return 0; fi
  down
  if up B-$t $h $m 40960 1 $aq; then
    bash $W/tools/ask.sh $PORT ctx32k prefill-only > $R/ask32-$t.txt 2>&1
    touch $R/s-$t.done
  else say "serve B $t: no health ($(grep -m1 '^E ' $R/serve-B-$t.log | cut -c1-200))"; fi
  down
}
run() {   # run TAG HOME MODEL WHAT [radiance args]; WHAT: g (genimg + gen) / s (dstep + metrics) / a (ask)
  local t=$1 h=$2 m=$3 wh=$4; shift 4
  [ -f $R/$t.done ] && return 0
  [ -e $m ] || { say "serve $t: no model"; return 0; }
  say "serve $t"
  if up $t $h $m 12288 4 1 "$@"; then
    case $wh in *g*)
      python3 $W/tools/genimg.py $PORT $W/prompts/img-prompts.jsonl $W/img $R/img-$t.jsonl 64 > $R/genimg-$t.txt 2>&1
      python3 $W/tools/gen.py $PORT $W/prompts/gen8.jsonl $R/txt-$t.jsonl 1 64 > /dev/null 2>&1 ;; esac
    case $wh in *a*) bash $W/tools/ask.sh $PORT ctx8k > $R/ask-$t.txt 2>&1 ;; esac
    case $wh in *s*)
      P=$PORT PROMPT=$W/prompts/short.txt LEVELS="1 4" bash $W/tools/dstep.sh > $R/dstep-$t-short.txt 2>&1
      P=$PORT PROMPT=$W/prompts/ctx8k.txt LEVELS="1" bash $W/tools/dstep.sh > $R/dstep-$t-8k.txt 2>&1 ;; esac
    curl -s -m 10 http://127.0.0.1:$PORT/metrics > $R/metrics-$t.txt
    touch $R/$t.done
  else say "serve $t: no health ($(grep -m1 '^E ' $R/serve-$t.log | cut -c1-200))"; fi
  down
}

pack K4AV $HD $W/recipes/K4AV.recipe --draft-model $DF
[ -f $P/K4AV.rad ] && [ ! -f $R/info-K4AV.txt ] && $INFO $P/K4AV.rad > $R/info-K4AV.txt 2>&1
pack K25A $HF $W/recipes/K25AL.recipe
pack K65A $HF $W/recipes/K65AL.recipe
while ! grep -q "ALL DONE" $W/logs/wm7.log; do sleep 60; done   # one card for w124
while :; do
  for c in 3 0 1 2; do
    exec 5>$L/card$c.lock
    if flock -n 5; then CARD=$c; break 2; fi
    exec 5>&-
  done
  sleep 30
done
say "card $CARD"
( flock -x 4; say "ram.lock exclusive (REF)"
  run REF $HF $BF g --placement layer_offload --host-pool-mib 30000 --num-speculative-tokens 0 ) 4>$L/ram.lock
exec 4>$L/ram.lock; flock -s 4
say "ram.lock shared"
kld K4A-on-prof $HD $P/K4A.rad 1 --profile-ops
kld K4AV-on $HD $P/K4AV.rad 1
for n in K25A K65A; do kld $n-frozen $HF $P/$n.rad 1; kld $n-off $HD $P/$n.rad 0; kld $n-on $HD $P/$n.rad 1; done
for r in 1 2; do   # K4A: today's kernels / dev AQ off / AQ on, interleaved (wm7's dev rounds did not start)
  aqserve K4A-frozen-r$r $HF $P/K4A.rad 1; aqserve K4A-off-r$r $HD $P/K4A.rad 0; aqserve K4A-on-r$r $HD $P/K4A.rad 1
done
for n in K25A K65A; do aqserve $n-off $HD $P/$n.rad 0; aqserve $n-on $HD $P/$n.rad 1; done
for n in K25A K65A; do [ -f $R/s-$n-on.done ] && [ -f $R/kld-$n-on.json ] && rm -f $P/$n.rad && say "$n deleted"; done
run OFF $HD $P/K4AV.rad gas --num-speculative-tokens 0
run ON  $HD $P/K4AV.rad gs
for x in REF:OFF OFF:ON; do
  a=${x%%:*}; b=${x#*:}
  for k in img txt; do
    [ -f $R/$k-$a.jsonl ] && [ -f $R/$k-$b.jsonl ] && python3 $W/tools/dcmp.py $R/$k-$a.jsonl $R/$k-$b.jsonl > $R/dcmp-$k-$a-vs-$b.txt 2>&1
  done
done
for k in img txt; do   # the stock trunk beside ours against the same reference
  [ -f $R/$k-REF.jsonl ] && [ -f $R7/$k-IQRoff.jsonl ] && python3 $W/tools/dcmp.py $R/$k-REF.jsonl $R7/$k-IQRoff.jsonl > $R/dcmp-$k-REF-vs-IQRoff.txt 2>&1
done
exec 4>&- 5>&-
say "ALL DONE (card $CARD released)"
