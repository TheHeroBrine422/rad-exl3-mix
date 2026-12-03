#!/bin/bash
# wm7.sh -- w124 #164 on box2 after the FUSE hang (d517103, home-dev4: FUSE opt-in): scope 2 (AQ) whole model + e2e,
# then scope 3 (vision + DFlash2), on one card. Replaces wm5's unfinished units and wm6. Restartable: units skip when
# their output exists. Log /data/q27/w124/logs/wm7.log. The ladder's final/ dirs are trimmed on box2 (lead, 11-13
# 06:35 UTC), so every pack reuses K4A's trunk (rad-convert --reuse).
#   packs (conv.lock + ram.lock exclusive, --no-error): K4F = K4A's weights, act f16 (the f16 path, A8 vs f16 e2e);
#     K4AV = K4A + the vision tower (bf16) + incoai/Qwen3.8-27B-DFlash2 (MXFP4 linears, u2 head, as IQR-V4 S), home-dev4
#   AQ: KLD (golden cut13) K4A dev4 AQ off / on (frozen: wm5, 0.07982), K4AV dev4 on (the tower and drafter beside the
#     trunk change nothing); servers K4A frozen / off / on x 2 rounds interleaved (ask ctx8k: sanity + 3 x 8k prefill;
#     dstep C 1 short; ask32: 3 x 32k prefill), K4F dev4 once
#   scope 3 (wm6's): REF bf16 (stock, layer_offload, ram.lock exclusive) / OFF / ON / IQRoff / IQRon: 9 image prompts
#     and 8 text prompts, 64 greedy tokens with top-20 logprobs (dcmp), dstep + /metrics (tokens a step: acceptance)
W=/data/q27/w124; Q=/data/q27; RAD=$Q/rad/install/bin/radiance; CONV=$Q/rad/install/bin/rad-convert; INFO=$Q/rad/install/bin/rad-info
HF=$Q/rad/home; HD=$W/home-dev4; P=$W/packs5; R=$W/res7; L=$Q/locks; G=$W/gold/golden-search27c-c-cut13
BF=$Q/models/qwen38-27b-bf16; DF=$W/models/Qwen3.8-27B-DFlash2; IQR=$W/ref/qwen3.8-27b-iq4r-s-v4.rad
mkdir -p $R
ulimit -n 65536
exec >> $W/logs/wm7.log 2>&1
say() { echo "$(date -u +%T) $*"; }
say "start (pid $$)"
while [ ! -d $HD ]; do say "waiting for $HD"; sleep 60; done
[ -f $P/K4A.rad ] || { say "no K4A"; exit 1; }
head -8 $W/prompts/gen-prompts.jsonl > $W/prompts/gen8.jsonl

ACTSET=()
for l in $(seq 0 63); do
  if [ $((l % 4)) = 3 ]; then ws="attn_qg attn_k attn_v attn_output"; else ws="ssm_qkv ssm_z ssm_out"; fi
  for w in $ws ffn_gate_up ffn_down; do ACTSET+=(--set "exl3.act.blk.$l.$w.weight=a8g128"); done
done
pack() {   # pack NAME HOME RECIPE ACT(0/1) [rad-convert args]
  local n=$1 h=$2 rc=$3 a=$4; shift 4
  [ -f $P/$n.rad ] && return 0
  [ "$(df --output=avail -BG /data | tail -1 | tr -dc 0-9)" -gt 130 ] || { say "pack $n: under 130 GB free, skipped"; return 1; }
  rm -f $P/$n.rad.part
  say "pack $n: waiting for conv.lock + ram.lock (exclusive)"
  ( flock -x 7; flock -x 6; say "pack $n: start"
    if [ $a = 1 ]; then AS=("${ACTSET[@]}"); else AS=(); fi
    cd $Q && RADIANCE_HOME=$h RADIANCE_HOST_DEVICES=1 nice -n 10 $CONV models/qwen38-27b-bf16 --recipe $rc \
      --set quantization_config.quant_method=exl3 "${AS[@]}" --reuse $P/K4A.rad --no-error "$@" -o $P/$n.rad.part \
      > $W/logs/pack7-$n.log 2>&1 && mv $P/$n.rad.part $P/$n.rad
    say "pack $n: rc $? $(ls -la $P/$n.rad 2>/dev/null | awk '{print $5}')"
  ) 7>$L/conv.lock 6>$L/ram.lock
}
cat $W/recipes/K4A.recipe - > $W/recipes/K4AV.recipe <<'EOF'
dflash.draft_head.weight rtn codes=u2 zero=u8 group=128 scale=f16 rule=search
dflash.fc.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_q.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_k.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_v.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.attn_output.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.ffn_gate_up.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
dflash.blk.*.ffn_down.weight rtn codes=fp4_e2m1 group=32 scale=e8m0
EOF
pack K4F $HF $W/recipes/K4A.recipe 0
pack K4AV $HD $W/recipes/K4AV.recipe 1 --draft-model $DF
[ -f $P/K4AV.rad ] && [ ! -f $R/info-K4AV.txt ] && $INFO $P/K4AV.rad > $R/info-K4AV.txt 2>&1

kld() {   # kld TAG HOME PACK AQ
  local t=$1 h=$2 m=$3 aq=$4
  [ -f $R/kld-$t.json ] && return 0
  [ -f $m ] || { say "kld $t: no pack"; return 0; }
  say "kld $t"
  QWEN35_EXL3_AQ=$aq ROCR_VISIBLE_DEVICES=$CARD RADIANCE_HOME=$h timeout 1800 $RAD --model $m --tp 1 --kv-cache-dtype bf16 \
    --max-model-len 16384 --max-num-seqs 1 --host-headroom-mib 8192 --kld-ref $G --kld-out $R/kld-$t.json.part > $R/kld-$t.log 2>&1 \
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

while :; do
  for c in 3 0 1 2; do
    exec 5>$L/card$c.lock
    if flock -n 5; then CARD=$c; break 2; fi
    exec 5>&-
  done
  sleep 30
done
say "card $CARD"
# scope 3's REF first: bf16 with layer offload pins host memory, ram.lock exclusive for it alone
( flock -x 4; say "ram.lock exclusive (REF)"
  run REF $HF $BF g --placement layer_offload --num-speculative-tokens 0 ) 4>$L/ram.lock
exec 4>$L/ram.lock; flock -s 4
say "ram.lock shared"
# scope 2
kld K4A-off $HD $P/K4A.rad 0; kld K4A-on $HD $P/K4A.rad 1; kld K4AV-on $HD $P/K4AV.rad 1
for r in 1 2; do
  aqserve K4A-frozen-r$r $HF $P/K4A.rad 1; aqserve K4A-off-r$r $HD $P/K4A.rad 0; aqserve K4A-on-r$r $HD $P/K4A.rad 1
done
aqserve K4F-dev $HD $P/K4F.rad 1
[ -f $R/s-K4F-dev.done ] && rm -f $P/K4F.rad && say "K4F deleted"
# scope 3
run OFF $HD $P/K4AV.rad gas --num-speculative-tokens 0
run ON  $HD $P/K4AV.rad gs
run IQRoff $HF $IQR gs --num-speculative-tokens 0
run IQRon  $HF $IQR s
for x in REF:OFF REF:IQRoff OFF:ON; do
  a=${x%%:*}; b=${x#*:}
  for k in img txt; do
    [ -f $R/$k-$a.jsonl ] && [ -f $R/$k-$b.jsonl ] && python3 $W/tools/dcmp.py $R/$k-$a.jsonl $R/$k-$b.jsonl > $R/dcmp-$k-$a-vs-$b.txt 2>&1
  done
done
exec 4>&- 5>&-
say "ALL DONE (card $CARD released)"
